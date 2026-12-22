"""Standalone queue & worker for SeqCPR across all 5 datasets and 4 native backbones (GRU4Rec, CORE, DIN, DIEN)."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import gc
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
for p in (str(HERE), str(PROJECT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import native_category_alpha_sweep as sweep
import native_category_cpr_run as native
import native_kuairand_cpr_sweep as kr_sweep
import native_kuairand_data as kr_data
import pmixer_seqcpr_final_run as ebg
import pmixer_kuairand_tapes as pure
import pmixer_sh_cpr_run as v3
from official_cpr_data import digest
from official_cpr_train import ndcg10
from standard_ssl_rank import METRICS as RANK_METRICS


OUT_ROOT = HERE / "native_ebg_cpr_runs"
VARIANT_NAME = "ebg_cpr_final"
TUNING_SEED = 26112111
DEFAULT_SEEDS = (26112103, 26112104, 26112105)
BACKBONES = ("gru4rec", "core", "din", "dien")
DATASETS = ("kuairand", "ml1m", "beauty", "sports", "yelp")
ALL_FIVE_BACKBONES = ("sasrec", "gru4rec", "core", "din", "dien")

BASE_SCALE = 4.5
K_POS = 8
BETA_INTRA = 2.0
ALPHA_GRID = (0.05, 0.2, 0.5, 1.0)
ALPHA_LOW_EXT_005 = (0.025, 0.1)
ALPHA_LOW_EXT_020 = (0.075, 0.125)
ALPHA_EXT_GRID = (1.5, 2.0)
FALLBACK_TAU = {
    "sports": 150.0,
    "beauty": 20.0,
    "yelp": 20.0,
    "kuairand": 150.0,
    "ml1m": 0.0,
}

# Run fast complete KuaiRand & ML-1M 5-backbone tables first, then fast GRU4Rec/CORE, then slower DIN/DIEN.
CELL_QUEUE = (
    ("kuairand", "gru4rec"),
    ("kuairand", "core"),
    ("kuairand", "din"),
    ("kuairand", "dien"),
    ("ml1m", "gru4rec"),
    ("ml1m", "core"),
    ("ml1m", "din"),
    ("ml1m", "dien"),
    ("beauty", "gru4rec"),
    ("beauty", "core"),
    ("sports", "gru4rec"),
    ("sports", "core"),
    ("yelp", "gru4rec"),
    ("yelp", "core"),
    ("beauty", "din"),
    ("beauty", "dien"),
    ("sports", "din"),
    ("sports", "dien"),
    ("yelp", "din"),
    ("yelp", "dien"),
)


def cell_tag(tau, alpha_uc, beta_intra=BETA_INTRA):
    return f"t{float(tau):g}_a{float(alpha_uc):g}_b{float(beta_intra):g}"


def resolve_dataset_tau(dataset):
    """Read dataset-level VALID tau choice without touching TEST; fallback to constant map."""
    choice_path = ebg.OUT_ROOT / dataset / "tuning" / "CHOICE.json"
    if choice_path.is_file():
        return float(json.loads(choice_path.read_text(encoding="utf-8"))["selected"]["tau"])
    return float(FALLBACK_TAU[dataset])


def causal_prefixes(seq, rows, positions):
    """Shift each sampled causal prefix to the right edge; future events never enter the encoder."""
    columns = positions[:, None] + np.arange(1 - seq.shape[1], 1)
    return np.where(columns >= 0, seq[rows[:, None], columns.clip(min=0)], 0)


def extract_backbone_reps(model, module, backbone, owners, prefixes):
    """Extract causal prefix hidden state and callable item lookup for the given native backbone."""
    if backbone in ("din", "dien"):
        device = next(model.parameters()).device
        readers, history, lengths, _ = module._pack(model, owners, prefixes)
        sparse, _ = model.embedding_layer(readers, history)
        token = sparse["item"].flatten(start_dim=-2)
        if backbone == "din":
            query = token[torch.arange(len(token), device=device), lengths - 1]
            hidden = model.attention(query, token, lengths).squeeze(1)
        else:
            packed = torch.nn.utils.rnn.pack_padded_sequence(
                token, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            _, hidden = model.interset_extractor.gru(packed)
            hidden = hidden[-1]

        def item_embedding(ids):
            sparse_i, _ = model.embedding_layer(readers, ids[:, None])
            return sparse_i["item"].flatten(start_dim=-2).squeeze(1)

        return hidden, item_embedding

    return model.history_representation(prefixes), model.item_emb


def auxiliary_loss(aux, model, module, backbone, batch):
    """Compute SeqCPR auxiliary loss on sampled causal FIT transitions for any native backbone."""
    seq, users, targets = batch
    sampled = aux.sample_transitions(seq, users, targets)
    if sampled is None:
        return next(model.parameters()).new_zeros(())
    rows, positions, owners, items, categories = sampled
    prefixes = causal_prefixes(seq, rows, positions)
    hidden, item_embedding = extract_backbone_reps(model, module, backbone, owners, prefixes)
    return aux.transition_loss(hidden, item_embedding, owners, items, categories)[0]


def _clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_native_model(dataset, backbone, train, spec, seed, device):
    module = import_module(native.MODELS[backbone])
    if dataset == "kuairand":
        items = int(spec["items"])
        num_users = int(spec["readers"])
    else:
        items = int(spec["geometry"]["items"])
        num_users = int(spec["geometry"]["users"])
    topics = train["categories"]
    sampler = None

    if backbone in ("din", "dien"):
        model = module.build(backbone, num_users, topics, device, maxlen=native.OPTIONS["maxlen"])
        optimizer = torch.optim.Adam(model.parameters(), lr=native.OPTIONS["lr"])
    elif backbone == "gru4rec":
        model = module.build(
            items,
            seed,
            device,
            batch_size=native.OPTIONS["batch_size"],
            learning_rate=native.OPTIONS["lr"],
        )
        sampler = (
            kr_sweep.positive_sampler(module, model, train["targets"])
            if dataset == "kuairand"
            else model.make_sampler(train["items"])
        )
        optimizer = model.optimizer([])
    elif backbone == "core":
        model = module.build(items, maxlen=native.OPTIONS["maxlen"], seed=seed, device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=native.OPTIONS["lr"])
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    return module, model, optimizer, sampler, items, topics


def _eval_kuairand_native_test(model, module, backbone, spec, seed_dir, seed, label_cache):
    """Evaluate KuaiRand randomized & ordinary TEST identically to native/pmixer protocols."""
    import hashlib
    import jok_kuairand_standard_confirmation as ordinary
    import official_kuairand_ssl_eval as kr_eval
    from jok_e2e_metadata_erpr_test import _test_context
    from jok_erpr_test_metric_engine import METRICS as ENGINE_METRICS, SlateMetrics
    from q90_data_metrics import Panel, Ranking
    from standard_ssl_kuairand_tail import ORDINARY, ordinary_manifest

    rand_panel = kr_data.test_features("randomized", spec)
    ord_panel = kr_data.test_features("ordinary", spec)
    rand_scores = kr_sweep.score_slates(model, module, backbone, rand_panel, spec["items"])
    ord_scores = kr_sweep.score_slates(model, module, backbone, ord_panel, spec["items"])

    if "randomized" not in label_cache:
        import official_sasrec as sasrec_native

        run = sasrec_native.manifest(pure.DATA)
        rand_support = kr_eval.tape_support(pure.DATA / "TEST_FEATURES.npz", run["geometry"]["candidate_count"])
        provider, panel, actual_geom = _test_context("kuairand", run["geometry"]["test_roster"])
        if actual_geom != run["geometry"] or panel.labels is not None or "freeze_test_labels" in provider:
            raise ValueError("Outcome-blind randomized KuaiRand roster changed.")
        rand_raw = dict(items=panel.items, offsets=panel.offsets, users=panel.users, history=panel.history)
        rand_labels = provider["open_test_labels"]()
        label_cache["randomized"] = (rand_raw, rand_labels, rand_support)

    if "ordinary" not in label_cache:
        ord_inputs = ordinary_manifest()
        ord_support = kr_eval.tape_support(ORDINARY / "TEST_FEATURES.npz", ord_inputs["geometry"]["candidates"])
        folder = kr_eval.files_for_ordinary(seed_dir, ord_inputs)
        freeze_sha = hashlib.sha256(ord_scores.tobytes()).hexdigest()
        ord_freeze, _, ord_raw = kr_eval.gate_ordinary(
            folder, ordinary, {str(seed): {VARIANT_NAME: ord_scores}}, freeze_sha
        )
        ord_labels = ordinary.open_labels(ord_freeze, {str(seed): {VARIANT_NAME: ord_scores}}, directory=folder)
        label_cache["ordinary"] = (ord_raw, ord_labels, ord_support)

    def measure_policy(raw, labels, support, scores):
        keep, offsets = support
        mask = np.repeat(keep, np.diff(offsets))
        subset_offsets = np.r_[0, np.cumsum(np.diff(offsets)[keep])]
        subset = Panel(
            dict(
                items=raw["items"][mask],
                history=raw["history"][keep],
                users=raw["users"][keep],
                offsets=subset_offsets,
                base=np.zeros(subset_offsets[-1], dtype=np.float32),
            ),
            False,
        )
        engine = SlateMetrics(Ranking(subset, labels[mask], "mind"))
        rows = engine.measure(scores[mask])
        return dict(zip(ENGINE_METRICS, rows.mean(axis=0).tolist()))

    rand_raw, rand_labels, rand_support = label_cache["randomized"]
    ord_raw, ord_labels, ord_support = label_cache["ordinary"]
    return {
        "randomized": measure_policy(rand_raw, rand_labels, rand_support, rand_scores),
        "ordinary": measure_policy(ord_raw, ord_labels, ord_support, ord_scores),
    }


def train_fit_valid(dataset, backbone, seed, tau, alpha_uc, work_dir):
    """Run 5 epochs FIT + VALID NDCG@10 selection without opening TEST."""
    device = torch.device("cuda", 0)
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    if dataset == "kuairand":
        train, spec = kr_data.load()
        valid = kr_data.valid_features(spec)
        batch_fn = kr_data.batch
        case = None
        parent = None
        tape = None
        blocked_base = pure.blocked(train) if backbone in ("din", "dien") else None
    else:
        case = sweep.Case(dataset, backbone)
        parent = sweep.registration(case)
        tape = sweep.fit_tape(case, parent)
        train, spec = tape.load()
        valid = sweep.panel(tape, case, parent, sweep.VALID)
        batch_fn = tape.batch
        blocked_base = tape.blocked(train) if backbone in ("din", "dien") else None

    module, model, optimizer, sampler, items, topics = _build_native_model(
        dataset, backbone, train, spec, seed, device
    )
    item_counts = np.bincount(train["targets"].astype(np.int64, copy=False), minlength=items + 1)
    aux = ebg.EmpiricalBayesGaugeCPR(
        topics,
        item_counts=item_counts,
        tau=tau,
        alpha_uc=alpha_uc,
        beta_intra=BETA_INTRA,
        base_scale=BASE_SCALE,
        k_pos=K_POS,
        seed=seed,
    ).to(device)
    assert sum(p.numel() for p in aux.parameters()) == 0

    work_dir.mkdir(parents=True, exist_ok=True)
    scratch = work_dir / "catalogue-scratch.npy"
    order_rng, rank_rng, behavior_rng = (np.random.RandomState(seed + i) for i in range(3))
    updates = 0
    curve_ndcg10 = []
    best_weights = None
    started = perf_counter()

    print(
        f"FIT {dataset}/{backbone} tau={tau:g} gamma_h={aux.gamma_h:.4f} alpha_uc={alpha_uc:g} "
        f"beta_intra={BETA_INTRA:g} seed={seed} targets={len(train['targets'])} GPU={torch.cuda.get_device_name()}",
        flush=True,
    )

    from torch_item_cpr_transfer import movie_metrics

    try:
        for epoch in range(1, native.OPTIONS["epochs"] + 1):
            model.train()
            aux.train()
            order = order_rng.permutation(len(train["targets"]))
            for left in range(0, len(order), native.OPTIONS["batch_size"]):
                indices = order[left:left + native.OPTIONS["batch_size"]]
                batch = batch_fn(train, indices)
                optimizer.zero_grad(set_to_none=True)
                aux_seed = seed + 100_000 + updates
                loss = native.train_step(
                    model,
                    module,
                    backbone,
                    batch,
                    blocked_base,
                    sampler,
                    topics,
                    None,
                    (rank_rng, behavior_rng),
                    device,
                    aux_seed,
                )
                with torch.random.fork_rng(devices=[device.index or 0]):
                    torch.manual_seed(aux_seed)
                    loss = loss + auxiliary_loss(aux, model, module, backbone, batch)
                loss.backward()
                optimizer.step()
                updates += 1
                if updates == 1 or updates % 1000 == 0:
                    print(
                        f"Epoch {epoch} update {updates} loss {loss.item():.6f}",
                        flush=True,
                    )

            if not torch.isfinite(loss).item():
                raise ValueError(f"Nonfinite loss on {dataset}/{backbone} seed={seed} ({tau}, {alpha_uc})")

            if dataset == "kuairand":
                score = float(ndcg10(kr_sweep.score_slates(model, module, backbone, valid, items), valid))
            else:
                with sweep.score_values(case, scratch, model, module, valid, parent["geometry"]) as scores:
                    score = float(movie_metrics(scores, valid, valid["positive"])["metrics"]["NDCG@10"])

            if not isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"Invalid VALID score {score} on {dataset}/{backbone}")

            if not curve_ndcg10 or score > max(curve_ndcg10):
                best_weights = {name: t.detach().to("cpu", copy=True) for name, t in model.state_dict().items()}
            curve_ndcg10.append(score)
            print(
                f"VALID {dataset}/{backbone} seed={seed} epoch={epoch} NDCG@10={score:.8f} "
                f"elapsed={perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        scratch.unlink(missing_ok=True)

    best_epoch = 1 + int(np.argmax(curve_ndcg10))
    return SimpleNamespace(
        model=model,
        module=module,
        case=case,
        parent=parent,
        tape=tape,
        spec=spec,
        best_weights=best_weights,
        best_epoch=best_epoch,
        valid_ndcg10=curve_ndcg10,
        valid_best_ndcg10=max(curve_ndcg10),
        updates=updates,
        elapsed_seconds=perf_counter() - started,
        gamma_h=aux.gamma_h,
    )


def plan_and_tune(eval_fn, tau_ds):
    """Exact 5-trial VALID coordinate selector: 4 alphas at tau_ds + 1 alt tau at best_alpha."""
    cache = {}
    history = []

    def probe(tau, alpha_uc, stage):
        key = (float(tau), float(alpha_uc))
        if key not in cache:
            score, meta = eval_fn(key[0], key[1], stage)
            cache[key] = (float(score), meta)
            history.append(
                {
                    "stage": stage,
                    "tau": key[0],
                    "alpha_uc": key[1],
                    "beta_intra": BETA_INTRA,
                    "valid_best_ndcg10": float(score),
                    **meta,
                }
            )
        return cache[key][0]

    # Stage 1: alpha_uc in {0.05, 0.2, 0.5, 1.0} at tau_ds (4 trials)
    s1 = [(a, probe(tau_ds, a, "stage1_alpha")) for a in ALPHA_GRID]
    best_alpha, best_s1 = max(s1, key=lambda x: x[1])

    # Bidirectional adaptive refinement (0 to 2 extra trials; total with tau toggle stays in 5..7)
    if best_alpha == 0.05:
        for low_alpha in ALPHA_LOW_EXT_005:
            low_score = probe(tau_ds, low_alpha, "stage1_alpha_low")
            if low_score > best_s1:
                best_alpha, best_s1 = low_alpha, low_score
    elif best_alpha == 0.2:
        for low_alpha in ALPHA_LOW_EXT_020:
            low_score = probe(tau_ds, low_alpha, "stage1_alpha_low")
            if low_score > best_s1:
                best_alpha, best_s1 = low_alpha, low_score
    elif best_alpha == ALPHA_GRID[-1]:
        for ext_alpha in ALPHA_EXT_GRID:
            ext_score = probe(tau_ds, ext_alpha, "stage1_alpha_ext")
            if ext_score > best_s1:
                best_alpha, best_s1 = ext_alpha, ext_score
            else:
                break

    # Stage 2: tau in {tau_ds, tau_alt} at best_alpha (+1 trial)
    tau_alt = 50.0 if float(tau_ds) == 0.0 else 0.0
    s2 = [(t, probe(t, best_alpha, "stage2_tau")) for t in (float(tau_ds), tau_alt)]
    best_tau, best_score = max(s2, key=lambda x: x[1])

    selected_gamma_h = cache[(float(best_tau), float(best_alpha))][1].get("gamma_h")
    return {
        "selected": {
            "tau": float(best_tau),
            "alpha_uc": float(best_alpha),
            "beta_intra": float(BETA_INTRA),
            "gamma_h": selected_gamma_h,
            "base_scale": BASE_SCALE,
            "k_pos": K_POS,
        },
        "best_valid_ndcg10": float(best_score),
        "trial_count": len(history),
        "trials": history,
    }


def tune_cell(dataset, backbone):
    """Run exact 5-trial VALID selection on TUNING_SEED without touching TEST."""
    cell_dir = OUT_ROOT / dataset / backbone
    tuning_dir = cell_dir / "tuning"
    choice_path = tuning_dir / "CHOICE.json"
    if choice_path.is_file():
        choice = json.loads(choice_path.read_text(encoding="utf-8"))
        print(
            f"[SKIP TUNING] {dataset}/{backbone} CHOICE.json -> {json.dumps(choice['selected'])} "
            f"(VALID N@10={choice['best_valid_ndcg10']:.6f})",
            flush=True,
        )
        return choice

    tuning_dir.mkdir(parents=True, exist_ok=True)
    tau_ds = resolve_dataset_tau(dataset)
    print(
        f"\n=== 5-TO-7 ADAPTIVE VALID TUNING ({dataset.upper()}/{backbone.upper()}, tau_ds={tau_ds:g}, tuning_seed={TUNING_SEED}) ===",
        flush=True,
    )

    def eval_trial(tau, alpha_uc, stage):
        tag = cell_tag(tau, alpha_uc)
        tdir = tuning_dir / tag
        tdir.mkdir(parents=True, exist_ok=True)
        res_path = tdir / "VALID_RESULT.json"
        if res_path.is_file():
            payload = json.loads(res_path.read_text(encoding="utf-8"))
            print(
                f"[SKIP TRIAL] {dataset}/{backbone} {tag} VALID N@10={payload['valid_best_ndcg10']:.6f}",
                flush=True,
            )
            return payload["valid_best_ndcg10"], {
                "tag": tag,
                "best_epoch": payload["best_epoch"],
                "gamma_h": payload["gamma_h"],
            }
        run = train_fit_valid(dataset, backbone, TUNING_SEED, tau, alpha_uc, tdir)
        payload = {
            "dataset": dataset,
            "backbone": backbone,
            "stage": stage,
            "tag": tag,
            "tuning_seed": TUNING_SEED,
            "tau": tau,
            "alpha_uc": alpha_uc,
            "beta_intra": BETA_INTRA,
            "gamma_h": run.gamma_h,
            "base_scale": BASE_SCALE,
            "k_pos": K_POS,
            "best_epoch": run.best_epoch,
            "valid_best_ndcg10": run.valid_best_ndcg10,
            "valid_ndcg10": run.valid_ndcg10,
            "updates": run.updates,
            "elapsed_seconds": run.elapsed_seconds,
            "test_used_for_selection": False,
        }
        res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        del run
        _clear_cuda()
        return payload["valid_best_ndcg10"], {
            "tag": tag,
            "best_epoch": payload["best_epoch"],
            "gamma_h": payload["gamma_h"],
        }

    summary = plan_and_tune(eval_trial, tau_ds)
    choice = {
        "dataset": dataset,
        "backbone": backbone,
        "variant": VARIANT_NAME,
        "tuning_seed": TUNING_SEED,
        "tau_ds": tau_ds,
        "grids": {
            "alpha_uc": list(ALPHA_GRID),
            "alpha_uc_low_if_005": list(ALPHA_LOW_EXT_005),
            "alpha_uc_low_if_020": list(ALPHA_LOW_EXT_020),
            "alpha_uc_ext_if_rising": list(ALPHA_EXT_GRID),
            "tau_candidates": [tau_ds, 50.0 if tau_ds == 0.0 else 0.0],
        },
        "base_scale": BASE_SCALE,
        "beta_intra": BETA_INTRA,
        "k_pos": K_POS,
        "test_used_for_selection": False,
        **summary,
    }
    choice_path.write_text(json.dumps(choice, indent=2), encoding="utf-8")
    print(
        f"SELECTED {dataset.upper()}/{backbone.upper()} ({choice['trial_count']} trials): "
        f"{json.dumps(choice['selected'])} | VALID N@10={choice['best_valid_ndcg10']:.6f}",
        flush=True,
    )
    return choice


def run_selected_seed(dataset, backbone, seed, choice, label_cache):
    sel = choice["selected"]
    seed_dir = OUT_ROOT / dataset / backbone / "selected" / f"seed-{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    test_path = seed_dir / "TEST_RESULT.json"
    ckpt_meta_path = seed_dir / "CHECKPOINT.json"
    weights_path = seed_dir / "BEST.pt"

    if test_path.is_file():
        print(f"[SKIP TEST] {dataset}/{backbone} seed={seed} already has TEST_RESULT.json", flush=True)
        return json.loads(test_path.read_text(encoding="utf-8"))

    run = train_fit_valid(dataset, backbone, seed, sel["tau"], sel["alpha_uc"], seed_dir)
    pending_pt = weights_path.with_suffix(".pending")
    torch.save(run.best_weights, pending_pt)
    pending_pt.replace(weights_path)

    ckpt_meta = {
        "dataset": dataset,
        "backbone": backbone,
        "variant": VARIANT_NAME,
        "seed": seed,
        "tuning_seed": choice["tuning_seed"],
        **sel,
        "gamma_h": run.gamma_h,
        "best_epoch": run.best_epoch,
        "valid_ndcg10": run.valid_ndcg10,
        "updates": run.updates,
        "elapsed_seconds": run.elapsed_seconds,
        "weights_sha256": digest(weights_path),
    }
    ckpt_meta_path.write_text(json.dumps(ckpt_meta, indent=2), encoding="utf-8")

    # Restore best VALID checkpoint and evaluate TEST strictly once.
    run.model.load_state_dict(run.best_weights, strict=True)
    if dataset == "kuairand":
        policies = _eval_kuairand_native_test(
            run.model, run.module, backbone, run.spec, seed_dir, seed, label_cache
        )
        test_payload = {
            "dataset": dataset,
            "backbone": backbone,
            "variant": VARIANT_NAME,
            "seed": seed,
            **sel,
            "gamma_h": run.gamma_h,
            "best_epoch": run.best_epoch,
            "valid_best_ndcg10": run.valid_best_ndcg10,
            "policies": policies,
            "checkpoint_sha256": digest(ckpt_meta_path),
            "weights_sha256": digest(weights_path),
            "test_used_for_selection": False,
        }
        test_path.write_text(json.dumps(test_payload, indent=2), encoding="utf-8")
        r_m, o_m = policies["randomized"], policies["ordinary"]
        print(
            f"TEST kuairand/{backbone} seed={seed} (best_epoch={run.best_epoch}) | "
            f"RAND[AUC={r_m['auc']:.4f} MRR={r_m['mrr']:.4f} N@5={r_m['ndcg5']:.4f} N@10={r_m['ndcg10']:.4f}] | "
            f"ORD[AUC={o_m['auc']:.4f} MRR={o_m['mrr']:.4f} N@5={o_m['ndcg5']:.4f} N@10={o_m['ndcg10']:.4f}]",
            flush=True,
        )
    else:
        from torch_item_cpr_transfer import movie_metrics

        features = sweep.panel(run.tape, run.case, run.parent, sweep.TEST_FEATURES, fit_checkpoint_verified=True)
        scratch = seed_dir / "catalogue-scratch.npy"
        try:
            with sweep.score_values(run.case, scratch, run.model, run.module, features, run.parent["geometry"]) as scores:
                test_metrics = movie_metrics(
                    scores, features, np.load(run.case.inputs.parent / sweep.TARGETS, allow_pickle=False)
                )
        finally:
            scratch.unlink(missing_ok=True)

        test_payload = {
            "dataset": dataset,
            "backbone": backbone,
            "variant": VARIANT_NAME,
            "seed": seed,
            **sel,
            "gamma_h": run.gamma_h,
            "best_epoch": run.best_epoch,
            "valid_best_ndcg10": run.valid_best_ndcg10,
            "metrics": test_metrics,
            "checkpoint_sha256": digest(ckpt_meta_path),
            "weights_sha256": digest(weights_path),
            "test_used_for_selection": False,
        }
        test_path.write_text(json.dumps(test_payload, indent=2), encoding="utf-8")
        m = test_metrics["metrics"]
        print(
            f"TEST {dataset}/{backbone} seed={seed} (best_epoch={run.best_epoch}) | "
            f"AUC={m['AUC']:.4f} MRR={m['MRR']:.4f} N@5={m['NDCG@5']:.4f} "
            f"N@10={m['NDCG@10']:.4f} Hit@5={m['Hit@5']:.4f} Hit@10={m['Hit@10']:.4f}",
            flush=True,
        )

    del run
    _clear_cuda()
    return test_payload


def _agg_compact(vals):
    return {
        m: {
            "mean": mean(v[m] for v in vals),
            "sd": stdev(v[m] for v in vals) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }
        for m in RANK_METRICS if m in vals[0]
    }


def _agg_kuairand(vals):
    metrics = ("auc", "mrr", "ndcg5", "ndcg10")
    out = {
        m: {
            "mean": mean(v[m] for v in vals),
            "sd": stdev(v[m] for v in vals) if len(vals) > 1 else 0.0,
        }
        for m in metrics
    }
    out["n"] = len(vals)
    return out


def _normalize_kr_policy(raw_pol):
    m = raw_pol.get("metrics", raw_pol)
    if "AUC" in m:
        return {"auc": m["AUC"], "mrr": m["MRR"], "ndcg5": m["NDCG@5"], "ndcg10": m["NDCG@10"]}
    return m


def _collect_native_refs(dataset, backbone, seeds):
    """Collect any completed native Base / Item CPR / Category CPR / SH-CPR v3 reference metrics."""
    refs = {}
    if dataset == "kuairand":
        roots = {
            "base": [(HERE / "native_kuairand_cpr_sweep_runs" / backbone / "base" / "runs", "seed-{s}/TEST_RESULT.json")],
            "item_cpr": [(HERE / "native_kuairand_cpr_sweep_runs" / backbone / "item_cpr" / "runs", "seed-{s}/TEST_RESULT.json")],
            "category_cpr": [(HERE / "native_kuairand_cpr_sweep_runs" / backbone / "ours" / "runs", "seed-{s}/TEST_RESULT.json")],
        }
        for name, candidates in roots.items():
            for base_dir, pat in candidates:
                rows = [
                    json.loads((base_dir / pat.format(s=s)).read_text(encoding="utf-8"))
                    for s in seeds
                    if (base_dir / pat.format(s=s)).is_file()
                ]
                if rows:
                    refs[name] = {
                        pol: _agg_kuairand([_normalize_kr_policy(r["policies"][pol]) for r in rows])
                        for pol in ("randomized", "ordinary")
                    }
                    break
        return refs

    candidates = {
        "base": [
            (HERE / "native_category_cpr_runs" / dataset / backbone / "base", "seed-{s}/TEST_RESULT.json"),
            (HERE / "native_category_extension_runs" / dataset / backbone / "base", "seed-{s}/TEST_RESULT.json"),
        ],
        "item_cpr": [
            (HERE / "native_category_extension_runs" / dataset / backbone / "item_cpr", "seed-{s}/TEST_RESULT.json"),
            (HERE / "native_catalog_item_main_runs" / dataset / backbone, "seed-{s}/TEST_RESULT.json"),
        ],
        "category_cpr": [
            (HERE / "category_cpr_ml1m_transfer_runs" / backbone / "ours" / "runs" if dataset == "ml1m" else HERE / "native_category_extension_runs" / dataset / backbone / "ours", "seed-{s}/TEST_RESULT.json"),
            (HERE / "native_category_cpr_runs" / dataset / backbone / "ours", "seed-{s}/TEST_RESULT.json"),
        ],
        "sh_cpr_v3": [
            (HERE / "native_sh_cpr_v3_runs" / dataset / backbone, "seed-{s}/TEST_RESULT.json"),
        ],
    }
    for name, c_list in candidates.items():
        for base_dir, pat in c_list:
            vals = []
            for s in seeds:
                p = base_dir / pat.format(s=s)
                if p.is_file():
                    vals.append(json.loads(p.read_text(encoding="utf-8"))["metrics"]["metrics"])
            if vals:
                refs[name] = _agg_compact(vals)
                break
    return refs


def _agg_sasrec_refs(dataset, seeds):
    """Gather SASRec Base / Item CPR / Category CPR / SH-CPR v3 reference metrics from sealed runs."""
    refs = {}
    if dataset == "kuairand":
        eight_path = HERE / "pmixer_runs" / "kuairand" / "EIGHT_METHOD_POLICIES_RESULT.json"
        if eight_path.is_file():
            eight = json.loads(eight_path.read_text(encoding="utf-8"))
            for arm, label in (("base", "base"), ("item_cpr", "item_cpr"), ("ours", "category_cpr")):
                refs[label] = {
                    pol: {
                        m: {
                            "mean": eight["full_policy"][pol]["mean_and_seed_sd"][arm][m]["mean"],
                            "sd": eight["full_policy"][pol]["mean_and_seed_sd"][arm][m]["seed_sd"],
                        }
                        for m in ("auc", "mrr", "ndcg5", "ndcg10")
                    }
                    for pol in ("randomized", "ordinary")
                }
        v3_sum = HERE / "sh_cpr_runs" / "kuairand" / "sh_cpr_v3_s4_k8" / "SUMMARY_TEST.json"
        if v3_sum.is_file():
            vd = json.loads(v3_sum.read_text(encoding="utf-8"))
            refs["sh_cpr_v3"] = {pol: vd[pol] for pol in ("randomized", "ordinary") if pol in vd}
        return refs

    sources = (
        ("base", HERE / "pmixer_runs" / dataset / "base" / "runs"),
        ("item_cpr", HERE / "pmixer_runs" / dataset / "item_cpr" / "runs"),
        ("category_cpr", HERE / "pmixer_runs" / dataset / "ours" / "runs"),
        ("sh_cpr_v3", HERE / "sh_cpr_runs" / dataset / "sh_cpr_v3_s4_k8"),
    )
    for label, root_dir in sources:
        vals = [
            json.loads((root_dir / f"seed-{s}" / "TEST_RESULT.json").read_text(encoding="utf-8"))["metrics"]["metrics"]
            for s in seeds
            if (root_dir / f"seed-{s}" / "TEST_RESULT.json").is_file()
        ]
        if vals:
            refs[label] = _agg_compact(vals)
    return refs


def _fmt_ms(stat):
    if not stat or "mean" not in stat:
        return "—"
    return f"{stat['mean']:.4f} ± {stat.get('sd', 0.0):.4f}"


def _fmt_ms_tex(stat):
    if not stat or "mean" not in stat:
        return "--"
    return f"${stat['mean']:.4f} \\pm {stat.get('sd', 0.0):.4f}$"


def export_paper_backbone_tables(summary):
    """Write publication-ready Markdown and LaTeX multi-backbone comparison tables."""
    bb_labels = {"sasrec": "SASRec", "gru4rec": "GRU4Rec", "din": "DIN", "core": "CORE", "dien": "DIEN"}
    method_labels = (
        ("base", "Base"),
        ("item_cpr", "Item CPR"),
        ("category_cpr", "Category CPR"),
        ("sh_cpr_v3", "SH-CPR v3"),
        (VARIANT_NAME, "SeqCPR (Ours)"),
    )
    sections = (
        ("kuairand", "randomized", "KuaiRand-Pure (Randomized)"),
        ("kuairand", "ordinary", "KuaiRand-Pure (Ordinary)"),
        ("ml1m", None, "MovieLens-1M"),
        ("beauty", None, "Amazon Beauty"),
        ("sports", None, "Amazon Sports"),
        ("yelp", None, "Yelp"),
    )

    md_lines = [
        "# SeqCPR Multi-Backbone Evaluation Across 5 Datasets (3-Seed Sealed TEST)",
        "",
        "Format: `mean ± sd` across seeds `(26112103, 26112104, 26112105)` (note: `—` indicates a pending or uncomputed cell).",
        "",
    ]
    tex_lines = [
        "% Auto-generated by native_seqcpr_run.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Cross-backbone generalization of SeqCPR across five datasets (3-seed sealed TEST, mean $\pm$ sd).}",
        r"\label{tab:ebg-cpr-backbones}",
    ]

    for ds, pol, title in sections:
        ds_row = summary.get(ds, {})
        md_lines.extend([
            f"## {title}",
            "",
            "| Backbone | Method | AUC | MRR | NDCG@5 | NDCG@10 |",
            "|---|---|---:|---:|---:|---:|",
        ])
        tex_lines.extend([
            r"\begin{tabular}{llcccc}",
            r"\toprule",
            rf"\multicolumn{{6}}{{l}}{{\textbf{{{title}}}}} \\",
            r"\midrule",
            r"Backbone & Method & AUC & MRR & NDCG@5 & NDCG@10 \\",
            r"\midrule",
        ])
        for bb in ALL_FIVE_BACKBONES:
            bb_data = ds_row.get(bb, {})
            for m_key, m_name in method_labels:
                if pol is not None:
                    stats = bb_data.get(pol) if m_key == VARIANT_NAME else bb_data.get("references", {}).get(m_key, {}).get(pol)
                    cols = ("auc", "mrr", "ndcg5", "ndcg10")
                else:
                    stats = bb_data.get(VARIANT_NAME) if m_key == VARIANT_NAME else bb_data.get("leaderboard", {}).get(m_key)
                    cols = ("AUC", "MRR", "NDCG@5", "NDCG@10")
                if not stats:
                    vals_md = ["—"] * 4
                    vals_tex = ["--"] * 4
                else:
                    vals_md = [_fmt_ms(stats.get(c)) for c in cols]
                    vals_tex = [_fmt_ms_tex(stats.get(c)) for c in cols]
                md_name = f"**{m_name}**" if m_key == VARIANT_NAME and stats else m_name
                md_lines.append(f"| {bb_labels[bb]} | {md_name} | {' | '.join(vals_md)} |")
                tex_name = rf"\textbf{{{m_name}}}" if m_key == VARIANT_NAME and stats else m_name
                tex_lines.append(f"{bb_labels[bb]} & {tex_name} & {' & '.join(vals_tex)} \\\\")
            tex_lines.append(r"\midrule")
        md_lines.append("")
        tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\vspace{4pt}"])

    tex_lines.append(r"\end{table*}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "PAPER_BACKBONE_TABLE.md").write_text("\n".join(md_lines), encoding="utf-8")
    (OUT_ROOT / "PAPER_BACKBONE_TABLE.tex").write_text("\n".join(tex_lines), encoding="utf-8")


def update_all_backbones_summary():
    """Aggregate SASRec (from ebg_cpr_final_runs) + all completed native backbones across all 5 datasets."""
    summary = {}
    for ds in DATASETS:
        ds_row = {}
        sas_sum = ebg.OUT_ROOT / ds / "selected" / "SUMMARY_TEST.json"
        sas_refs = _agg_sasrec_refs(ds, DEFAULT_SEEDS)
        if sas_sum.is_file():
            sdata = json.loads(sas_sum.read_text(encoding="utf-8"))
            if ds == "kuairand":
                ds_row["sasrec"] = {
                    "selected": sdata.get("selected"),
                    "randomized": sdata.get("randomized"),
                    "ordinary": sdata.get("ordinary"),
                    "references": sas_refs,
                }
            else:
                lb = dict(sas_refs)
                if sdata["leaderboard"].get(VARIANT_NAME):
                    lb[VARIANT_NAME] = sdata["leaderboard"][VARIANT_NAME]
                ds_row["sasrec"] = {
                    "selected": sdata.get("selected"),
                    "ebg_cpr_final": sdata["leaderboard"].get(VARIANT_NAME),
                    "leaderboard": lb,
                }
        for bb in BACKBONES:
            sp = OUT_ROOT / ds / bb / "selected" / "SUMMARY_TEST.json"
            if sp.is_file():
                ds_row[bb] = json.loads(sp.read_text(encoding="utf-8"))
        summary[ds] = ds_row
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "ALL_BACKBONES_SUMMARY_TEST.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    export_paper_backbone_tables(summary)


def summarize_cell(dataset, backbone, seeds, choice, seed_results):
    sel_dir = OUT_ROOT / dataset / backbone / "selected"
    sel_dir.mkdir(parents=True, exist_ok=True)
    refs = _collect_native_refs(dataset, backbone, seeds)
    if dataset == "kuairand":
        summary = {
            "dataset": dataset,
            "backbone": backbone,
            "variant": VARIANT_NAME,
            "selected": choice["selected"],
            "tuning_seed": choice["tuning_seed"],
            "seeds": list(seeds),
            "randomized": _agg_kuairand([r["policies"]["randomized"] for r in seed_results]),
            "ordinary": _agg_kuairand([r["policies"]["ordinary"] for r in seed_results]),
            "references": refs,
        }
        (sel_dir / "SUMMARY_TEST.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"\n=== SeqCPR NATIVE SUMMARY ({dataset.upper()}/{backbone.upper()}, selected={json.dumps(choice['selected'])}) ===",
            flush=True,
        )
        for pol in ("randomized", "ordinary"):
            m = summary[pol]
            print(
                f"  [{pol:<10}] ebg_cpr_final (n={m['n']}) | AUC={m['auc']['mean']:.4f} MRR={m['mrr']['mean']:.4f} "
                f"N@5={m['ndcg5']['mean']:.4f} N@10={m['ndcg10']['mean']:.4f}",
                flush=True,
            )
            for ref_name, ref_obj in refs.items():
                rm = ref_obj[pol]
                print(
                    f"               {ref_name:<14} (n={rm['n']}) | AUC={rm['auc']['mean']:.4f} MRR={rm['mrr']['mean']:.4f} "
                    f"N@5={rm['ndcg5']['mean']:.4f} N@10={rm['ndcg10']['mean']:.4f}",
                    flush=True,
                )
    else:
        rows = dict(refs)
        rows[VARIANT_NAME] = _agg_compact([r["metrics"]["metrics"] for r in seed_results])
        summary = {
            "dataset": dataset,
            "backbone": backbone,
            "variant": VARIANT_NAME,
            "selected": choice["selected"],
            "tuning_seed": choice["tuning_seed"],
            "seeds": list(seeds),
            "ebg_cpr_final": rows[VARIANT_NAME],
            "leaderboard": rows,
        }
        (sel_dir / "SUMMARY_TEST.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"\n=== SeqCPR NATIVE SUMMARY ({dataset.upper()}/{backbone.upper()}, selected={json.dumps(choice['selected'])}) ===",
            flush=True,
        )
        for name, stats in rows.items():
            print(
                f"  {name:<16} n={stats['AUC']['n']} | AUC={stats['AUC']['mean']:.4f} MRR={stats['MRR']['mean']:.4f} "
                f"N@5={stats['NDCG@5']['mean']:.4f} N@10={stats['NDCG@10']['mean']:.4f}",
                flush=True,
            )
    print("", flush=True)
    update_all_backbones_summary()
    return summary


def run_worker(dataset, backbone, seeds):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    choice = tune_cell(dataset, backbone)
    label_cache = {}
    seed_results = [run_selected_seed(dataset, backbone, seed, choice, label_cache) for seed in seeds]
    summarize_cell(dataset, backbone, seeds, choice, seed_results)


def run_queue(cells, seeds):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = OUT_ROOT / "queue.log"
    with open(log_path, "a", encoding="utf-8") as lf:
        tee_out = v3.TeeStream(sys.stdout, lf)
        tee_err = v3.TeeStream(sys.stderr, lf)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            for idx, (dataset, backbone) in enumerate(cells, 1):
                print(
                    f"\n>>> QUEUE [{idx}/{len(cells)}] START {dataset}/{backbone} <<<",
                    flush=True,
                )
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--dataset",
                    dataset,
                    "--backbone",
                    backbone,
                    "--seeds",
                    *[str(s) for s in seeds],
                ]
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"Worker failed for {dataset}/{backbone} with exit code {proc.returncode}")
                print(f">>> QUEUE [{idx}/{len(cells)}] DONE {dataset}/{backbone} <<<", flush=True)


def _cpu_test_single_backbone(backbone):
    """Run CPU causality, 0-extra-param, gradient, and bias-invariance checks for one backbone."""
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    num_items, num_users, num_cats, seq_len, batch_sz = 32, 16, 5, 10, 20
    topics = np.zeros(num_items + 1, dtype=np.int32)
    topics[1:] = rng.randint(1, num_cats + 1, size=num_items)
    item_counts = np.zeros(num_items + 1, dtype=np.int64)
    item_counts[1:] = rng.randint(1, 100, size=num_items)

    seq = rng.randint(1, num_items + 1, size=(batch_sz, seq_len)).astype(np.int32)
    seq[:3, :4] = 0
    users = rng.randint(0, num_users, size=batch_sz).astype(np.int64)
    targets = rng.randint(1, num_items + 1, size=batch_sz).astype(np.int64)
    train_items = np.arange(1, num_items + 1, dtype=np.int64)

    module = import_module(native.MODELS[backbone])
    sampler = None
    blocked = [set() for _ in range(num_users)]
    for b_idx, u_idx in enumerate(users):
        blocked[int(u_idx)].update(int(x) for x in seq[b_idx] if x > 0)
        blocked[int(u_idx)].add(int(targets[b_idx]))
    if backbone in ("din", "dien"):
        model = module.build(backbone, num_users, topics, "cpu", maxlen=seq_len)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    elif backbone == "gru4rec":
        model = module.build(num_items, 0, "cpu", batch_size=batch_sz, learning_rate=0.001)
        sampler = model.make_sampler(np.tile(train_items, 3))
        optimizer = model.optimizer([])
    elif backbone == "core":
        model = module.build(num_items, maxlen=seq_len, seed=0, device="cpu")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    else:
        raise ValueError(backbone)

    aux = ebg.EmpiricalBayesGaugeCPR(
        topics, item_counts=item_counts, tau=50.0, alpha_uc=0.5, beta_intra=2.0, seed=0
    )
    assert sum(p.numel() for p in aux.parameters()) == 0

    # 1) Strict causality on extracted prefixes + backbone representations
    model.eval()
    with torch.no_grad():
        seq_mut = seq.copy()
        seq_mut[:, -1] = (seq_mut[:, -1] % num_items) + 1
        pos_mask = np.full(batch_sz, seq_len - 2, dtype=np.int64)
        rows = np.arange(batch_sz, dtype=np.int64)
        pref_a = causal_prefixes(seq, rows, pos_mask)
        pref_b = causal_prefixes(seq_mut, rows, pos_mask)
        assert np.array_equal(pref_a, pref_b), f"Prefix causality violated for {backbone}"
        ha, _ = extract_backbone_reps(model, module, backbone, users, pref_a)
        hb, _ = extract_backbone_reps(model, module, backbone, users, pref_b)
        causal_err = float((ha - hb).abs().max().item())
        assert causal_err == 0.0, f"Hidden causality violated for {backbone}: {causal_err}"

    # 2) Finite positive loss & finite non-zero gradients
    model.train()
    optimizer.zero_grad(set_to_none=True)
    rank_rng, beh_rng = np.random.RandomState(1), np.random.RandomState(2)
    base_loss = native.train_step(
        model, module, backbone, (seq, users, targets), blocked, sampler, topics, None, (rank_rng, beh_rng), "cpu", 100
    )
    aux_loss = auxiliary_loss(aux, model, module, backbone, (seq, users, targets))
    total = base_loss + aux_loss
    assert torch.isfinite(total).item() and aux_loss.item() > 0.0
    total.backward()
    grads = [p.grad._values() if p.grad.is_sparse else p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all().item() for g in grads)
    assert any(g.numel() > 0 and g.abs().max().item() > 0.0 for g in grads)
    optimizer.step()

    # 3) Exact additive bias invariance (< 1e-5) on extracted backbone reps
    with torch.no_grad():
        sampled = aux.sample_transitions(seq, users, targets)
        assert sampled is not None
        r_idx, p_idx, u_ids, x_ids, c_ids = sampled
        h, item_emb_fn = extract_backbone_reps(model, module, backbone, u_ids, causal_prefixes(seq, r_idx, p_idx))
        u_t = torch.as_tensor(u_ids, dtype=torch.long)
        x_t = torch.as_tensor(x_ids, dtype=torch.long)
        c_t = torch.as_tensor(c_ids, dtype=torch.long)
        h_rep, e_rep = aux.transform_representations(h, item_emb_fn(x_t), x_t)
        sim = h_rep @ e_rep.T
        a_u = torch.randn(h.size(0), 1)
        b_i = torch.randn(1, num_items + 1)
        sim_sh = sim + a_u + b_i[0, x_t][None, :]
        d_o = sim - sim.diagonal()[:, None]
        d_s = sim_sh - sim_sh.diagonal()[:, None]
        diff_u = u_t[:, None] != u_t[None, :]
        same_c = c_t[:, None] == c_t[None, :]
        diff_x = x_t[:, None] != x_t[None, :]
        intra = diff_u & same_c & diff_x
        cross = diff_u & (~same_c) & diff_x
        lo = ebg.v4.lse_tilted_exchange(d_o + d_o.T, intra, cross, 2.0)
        ls = ebg.v4.lse_tilted_exchange(d_s + d_s.T, intra, cross, 2.0)
        bias_err = float((ls - lo).abs().item())
        assert bias_err < 1e-5, f"Bias invariance failed for {backbone}: {bias_err}"
    return causal_err, float(aux_loss.item()), bias_err


def run_self_test():
    """CPU unit test across all 4 native backbones (with RecBole process isolation) + 5-trial planner."""
    res = {}
    for bb in ("gru4rec", "core"):
        res[bb] = _cpu_test_single_backbone(bb)

    # Isolate RecBole v1.2.1 check in a clean subprocess because CORE loaded RecBole v1.0.1.
    out = subprocess.check_output(
        [sys.executable, str(Path(__file__).resolve()), "--self-test-recbole121"],
        text=True,
    )
    rec121 = json.loads(out.strip().splitlines()[-1])
    for bb in ("din", "dien"):
        res[bb] = tuple(rec121[bb])

    # Verify bidirectional adaptive 5-to-7 trial planner across all 5 branches
    # Branch 1: peak at 0.5 -> no extension (total 5 trials) for both tau_ds=0.0 and tau_ds=150.0
    for tau_ds, expected_alt in ((0.0, 50.0), (150.0, 0.0)):
        seen = set()

        def mock_eval_5(tau, alpha, stage):
            key = (tau, alpha)
            assert key not in seen, f"Duplicate trial: {key}"
            seen.add(key)
            score = 0.5 - 0.01 * abs(alpha - 0.5) - 0.001 * abs(tau - expected_alt)
            return score, {"tag": cell_tag(tau, alpha), "gamma_h": float(tau / (tau + 25.0)) if tau > 0 else 0.0}

        plan_res = plan_and_tune(mock_eval_5, tau_ds)
        assert plan_res["trial_count"] == 5 and len(seen) == 5, f"Expected 5 trials, got {plan_res['trial_count']}"
        assert plan_res["selected"]["alpha_uc"] == 0.5 and plan_res["selected"]["tau"] == expected_alt

    # Branch 2: peak at 0.05 -> zooms into (0.025, 0.1), total 7 trials, upper ext skipped
    seen_l1 = set()

    def mock_eval_low005(tau, alpha, stage):
        key = (tau, alpha)
        assert key not in seen_l1, f"Duplicate trial: {key}"
        seen_l1.add(key)
        scores_a = {0.025: 0.62, 0.05: 0.58, 0.1: 0.55, 0.2: 0.50, 0.5: 0.45, 1.0: 0.40}
        return scores_a[alpha] + (0.001 if tau == 0.0 else 0.0), {"tag": cell_tag(tau, alpha), "gamma_h": 0.0}

    pl1 = plan_and_tune(mock_eval_low005, 150.0)
    assert pl1["trial_count"] == 7 and len(seen_l1) == 7
    assert (150.0, 1.5) not in seen_l1 and (150.0, 2.0) not in seen_l1
    assert pl1["selected"]["alpha_uc"] == 0.025 and pl1["selected"]["tau"] == 0.0

    # Branch 3: peak at 0.2 -> zooms into (0.075, 0.125), total 7 trials, upper ext skipped
    seen_l2 = set()

    def mock_eval_low020(tau, alpha, stage):
        key = (tau, alpha)
        assert key not in seen_l2, f"Duplicate trial: {key}"
        seen_l2.add(key)
        scores_a = {0.05: 0.48, 0.075: 0.52, 0.125: 0.60, 0.2: 0.56, 0.5: 0.50, 1.0: 0.42}
        return scores_a[alpha] + (0.001 if tau == 150.0 else 0.0), {"tag": cell_tag(tau, alpha), "gamma_h": 0.5}

    pl2 = plan_and_tune(mock_eval_low020, 150.0)
    assert pl2["trial_count"] == 7 and len(seen_l2) == 7
    assert (150.0, 1.5) not in seen_l2 and (150.0, 2.0) not in seen_l2
    assert pl2["selected"]["alpha_uc"] == 0.125 and pl2["selected"]["tau"] == 150.0

    # Branch 4: peak at 1.0 (1.5 drops -> stops before 2.0, total 6 trials)
    seen_6 = set()

    def mock_eval_6(tau, alpha, stage):
        key = (tau, alpha)
        assert key not in seen_6, f"Duplicate trial: {key}"
        seen_6.add(key)
        scores_a = {0.05: 0.40, 0.2: 0.45, 0.5: 0.50, 1.0: 0.55, 1.5: 0.54, 2.0: 0.60}
        return scores_a[alpha] + (0.002 if tau == 0.0 else 0.0), {"tag": cell_tag(tau, alpha), "gamma_h": 0.0}

    p6 = plan_and_tune(mock_eval_6, 150.0)
    assert p6["trial_count"] == 6 and len(seen_6) == 6 and (150.0, 2.0) not in seen_6
    assert p6["selected"]["alpha_uc"] == 1.0 and p6["selected"]["tau"] == 0.0

    # Branch 5: monotonically rising through 1.5 -> tests 2.0 (total 7 trials)
    seen_7 = set()

    def mock_eval_7(tau, alpha, stage):
        key = (tau, alpha)
        assert key not in seen_7, f"Duplicate trial: {key}"
        seen_7.add(key)
        return 0.40 + 0.05 * alpha + (0.001 if tau == 150.0 else 0.0), {"tag": cell_tag(tau, alpha), "gamma_h": 0.5}

    p7 = plan_and_tune(mock_eval_7, 150.0)
    assert p7["trial_count"] == 7 and len(seen_7) == 7
    assert p7["selected"]["alpha_uc"] == 2.0 and p7["selected"]["tau"] == 150.0

    summary_str = " ".join(f"{bb}(c={v[0]:.1e},loss={v[1]:.3f},bias={v[2]:.2e})" for bb, v in res.items())
    print(f"SELF-TEST PASSED | extra_params=0 planned_trials=5..7 (5 branches) | {summary_str}", flush=True)


def run_self_test_recbole121():
    out = {bb: list(_cpu_test_single_backbone(bb)) for bb in ("din", "dien")}
    print(json.dumps(out), flush=True)


def _parse_cells(raw_cells):
    out = []
    for item in raw_cells:
        ds, bb = item.split("/", 1)
        if ds not in DATASETS or bb not in BACKBONES:
            raise ValueError(f"Invalid cell {item!r}; use dataset/backbone from {DATASETS} x {BACKBONES}")
        out.append((ds, bb))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-recbole121", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--backbone", choices=BACKBONES)
    parser.add_argument("--cells", nargs="+", help="Optional dataset/backbone overrides, e.g. kuairand/gru4rec")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.self_test:
        run_self_test()
        return
    if args.self_test_recbole121:
        run_self_test_recbole121()
        return
    if args.worker:
        if not args.dataset or not args.backbone:
            parser.error("--worker requires --dataset and --backbone")
        run_worker(args.dataset, args.backbone, args.seeds)
        return

    cells = _parse_cells(args.cells) if args.cells else list(CELL_QUEUE)
    run_queue(cells, args.seeds)


if __name__ == "__main__":
    main()
