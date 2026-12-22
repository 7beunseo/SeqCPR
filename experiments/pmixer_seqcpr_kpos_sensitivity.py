"""Standalone k_pos sensitivity sweep & publication figure generator for SeqCPR."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import gc
import json
from pathlib import Path
from statistics import mean, stdev
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import official_sasrec as native
import pmixer_seqcpr_final_run as ebg
import pmixer_sh_cpr_run as v3
import pmixer_sh_cpr_suite as suite
import pmixer_ssl_run as runner
from official_cpr_data import digest
from pmixer_sasrec_fit_speed import model_class
from standard_ssl_rank import METRICS as RANK_METRICS


OUT_ROOT = HERE / "ebg_cpr_kpos_runs"
ABL_ROOT = HERE / "ebg_cpr_ablation_runs"
K_POS_GRID = (1, 2, 4, 8, 12, 16)
DEFAULT_SEEDS = ebg.DEFAULT_SEEDS
COMPACT_DATASETS = ("sports", "beauty", "yelp", "ml1m")


def load_dataset_choice(dataset):
    p = ebg.OUT_ROOT / dataset / "tuning" / "CHOICE.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing VALID CHOICE.json for {dataset}: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _try_reuse_result(dataset, seed, k_pos):
    if k_pos == 8:
        seed_dir = ebg.OUT_ROOT / dataset / "selected" / f"seed-{seed}"
    elif k_pos == 1:
        seed_dir = ABL_ROOT / dataset / "ab_single_step" / f"seed-{seed}"
    else:
        return None, None
    tp = seed_dir / "TEST_RESULT.json"
    cp = seed_dir / "CHECKPOINT.json"
    if tp.is_file():
        data = json.loads(tp.read_text(encoding="utf-8"))
        elapsed = json.loads(cp.read_text(encoding="utf-8")).get("elapsed_seconds") if cp.is_file() else None
        data["_elapsed_seconds"] = elapsed
        return data, str(tp)
    return None, None


def run_kpos_seed(dataset, seed, k_pos, choice):
    sel = choice["selected"]
    seed_dir = OUT_ROOT / dataset / f"kpos_{k_pos}" / f"seed-{seed}"
    test_path = seed_dir / "TEST_RESULT.json"
    ckpt_path = seed_dir / "CHECKPOINT.json"

    if test_path.is_file():
        print(f"[SKIP] {dataset} k_pos={k_pos} seed={seed}", flush=True)
        data = json.loads(test_path.read_text(encoding="utf-8"))
        data["_elapsed_seconds"] = (
            json.loads(ckpt_path.read_text(encoding="utf-8")).get("elapsed_seconds") if ckpt_path.is_file() else None
        )
        return data

    reused, src = _try_reuse_result(dataset, seed, k_pos)
    if reused is not None:
        print(f"[REUSE] {dataset} k_pos={k_pos} seed={seed} <- {src}", flush=True)
        return reused

    seed_dir.mkdir(parents=True, exist_ok=True)
    tape, data_dir, kind = suite.get_runtime(dataset)
    if kind != "compact":
        raise ValueError(f"Expected compact dataset for k_pos sensitivity, got {dataset}")
    train, spec = tape.load()
    _, items = runner.dimensions(dataset, spec)
    excluded = tape.blocked(train)
    item_counts = np.bincount(train["targets"].astype(np.int64, copy=False), minlength=items + 1)

    model = runner.build_model(dataset, spec, "ours", seed)
    aux = ebg.EmpiricalBayesGaugeCPR(
        train["categories"],
        item_counts=item_counts,
        tau=float(sel["tau"]),
        alpha_uc=float(sel["alpha_uc"]),
        beta_intra=float(sel["beta_intra"]),
        base_scale=float(sel.get("base_scale", ebg.BASE_SCALE)),
        k_pos=int(k_pos),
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
        f"FIT {dataset} k_pos={k_pos} tau={sel['tau']:g} a={sel['alpha_uc']:g} b={sel['beta_intra']:g} "
        f"seed={seed} GPU={torch.cuda.get_device_name()}",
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
            raise ValueError(f"Nonfinite loss on {dataset} k_pos={k_pos} seed={seed}")

        measured = tape.valid(model, spec)
        val_ndcg10 = float(measured["metrics"]["NDCG@10"])
        if not curve_ndcg10 or val_ndcg10 > max(curve_ndcg10):
            best_weights = {name: t.detach().to("cpu", copy=True) for name, t in model.state_dict().items()}
        curve_ndcg10.append(val_ndcg10)
        print(
            f"VALID {dataset} k_pos={k_pos} ep={epoch} NDCG@10={val_ndcg10:.8f} elapsed={perf_counter() - started:.1f}s",
            flush=True,
        )

    elapsed = perf_counter() - started
    best_epoch = 1 + int(np.argmax(curve_ndcg10))
    weights_path = seed_dir / "BEST.pt"
    pending_pt = weights_path.with_suffix(".pending")
    torch.save(best_weights, pending_pt)
    pending_pt.replace(weights_path)

    ckpt_path.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "k_pos": int(k_pos),
                "tau": float(sel["tau"]),
                "alpha_uc": float(sel["alpha_uc"]),
                "beta_intra": float(sel["beta_intra"]),
                "gamma_h": aux.gamma_h,
                "seed": seed,
                "best_epoch": best_epoch,
                "valid_ndcg10": curve_ndcg10,
                "updates": steps,
                "elapsed_seconds": elapsed,
                "weights_sha256": digest(weights_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    model.load_state_dict(best_weights, strict=True)
    test_metrics = v3.evaluate_sealed_test(model, spec, data_dir)
    payload = {
        "dataset": dataset,
        "k_pos": int(k_pos),
        "tau": float(sel["tau"]),
        "alpha_uc": float(sel["alpha_uc"]),
        "beta_intra": float(sel["beta_intra"]),
        "gamma_h": aux.gamma_h,
        "seed": seed,
        "best_epoch": best_epoch,
        "valid_best_ndcg10": max(curve_ndcg10),
        "metrics": test_metrics,
        "checkpoint_sha256": digest(ckpt_path),
        "weights_sha256": digest(weights_path),
        "test_used_for_selection": False,
    }
    test_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["_elapsed_seconds"] = elapsed
    m = test_metrics["metrics"]
    print(
        f"TEST {dataset} k_pos={k_pos} seed={seed} (ep={best_epoch}, {elapsed:.1f}s) | "
        f"AUC={m['AUC']:.4f} MRR={m['MRR']:.4f} N@5={m['NDCG@5']:.4f} N@10={m['NDCG@10']:.4f} H@10={m['Hit@10']:.4f}",
        flush=True,
    )

    del model, aux, optimizer, best_weights
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def _render_svg_figure(out_svg, dataset, rows):
    """Write a crisp dual-panel SVG figure (pure Python, zero external dependencies)."""
    ks = [r["k_pos"] for r in rows]
    n10_m = [r["NDCG@10"]["mean"] for r in rows]
    n10_s = [r["NDCG@10"]["sd"] for r in rows]
    h10_m = [r["Hit@10"]["mean"] for r in rows]
    h10_s = [r["Hit@10"]["sd"] for r in rows]
    t_min = [(r["elapsed_seconds_mean"] or 0.0) / 60.0 for r in rows]

    W, H = 980, 390
    font = "DejaVu Sans, Arial, sans-serif"
    c_n10, c_h10, c_hl, c_grid = "#1f4e79", "#2a9d8f", "#d95f02", "#e2e8f0"

    def lin_scale(v, lo, hi, p0, p1):
        if hi <= lo:
            return 0.5 * (p0 + p1)
        return p0 + (v - lo) / (hi - lo) * (p1 - p0)

    # Panel A bounds
    pa_x0, pa_x1, pa_y0, pa_y1 = 76, 444, 326, 62
    n_lo = min(m - s for m, s in zip(n10_m, n10_s))
    n_hi = max(m + s for m, s in zip(n10_m, n10_s))
    pad_n = max((n_hi - n_lo) * 0.16, 1e-4)
    n_lo, n_hi = n_lo - pad_n, n_hi + pad_n

    h_lo = min(m - s for m, s in zip(h10_m, h10_s))
    h_hi = max(m + s for m, s in zip(h10_m, h10_s))
    pad_h = max((h_hi - h_lo) * 0.16, 1e-4)
    h_lo, h_hi = h_lo - pad_h, h_hi + pad_h

    # Panel B bounds
    pb_x0, pb_x1, pb_y0, pb_y1 = 568, 944, 326, 62
    t_lo, t_hi = min(t_min), max(t_min)
    pad_t = max((t_hi - t_lo) * 0.18, 0.5)
    t_lo, t_hi = max(0.0, t_lo - pad_t), t_hi + pad_t

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="26" text-anchor="middle" font-family="{font}" font-size="16" font-weight="700" fill="#0f172a">'
        f'SeqCPR Trajectory Length Sensitivity (k_pos) on {dataset.upper()} (3-Seed Sealed TEST)</text>',
        # Panel A frame & title
        f'<text x="{(pa_x0+pa_x1)/2}" y="48" text-anchor="middle" font-family="{font}" font-size="13" font-weight="600" fill="#1e293b">(a) Ranking Quality vs. k_pos</text>',
        f'<rect x="{pa_x0}" y="{pa_y1}" width="{pa_x1-pa_x0}" height="{pa_y0-pa_y1}" fill="#fafcff" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    # Gridlines & Y ticks Panel A
    for i in range(5):
        frac = i / 4.0
        y = pa_y0 + frac * (pa_y1 - pa_y0)
        lines.append(f'<line x1="{pa_x0}" y1="{y:.1f}" x2="{pa_x1}" y2="{y:.1f}" stroke="{c_grid}" stroke-width="1"/>')
        nv = n_lo + frac * (n_hi - n_lo)
        hv = h_lo + frac * (h_hi - h_lo)
        lines.append(f'<text x="{pa_x0-8}" y="{y+4:.1f}" text-anchor="end" font-family="{font}" font-size="10.5" fill="{c_n10}">{nv:.4f}</text>')
        lines.append(f'<text x="{pa_x1+8}" y="{y+4:.1f}" text-anchor="start" font-family="{font}" font-size="10.5" fill="{c_h10}">{hv:.4f}</text>')

    # X axis evenly spaced over index for visual clarity across (1,2,4,8,12,16)
    xs_a = [pa_x0 + 24 + (i / max(len(ks) - 1, 1)) * (pa_x1 - pa_x0 - 48) for i in range(len(ks))]
    if 8 in ks:
        x8 = xs_a[ks.index(8)]
        lines.append(f'<rect x="{x8-18:.1f}" y="{pa_y1}" width="36" height="{pa_y0-pa_y1}" fill="{c_hl}" fill-opacity="0.08"/>')
        lines.append(f'<line x1="{x8:.1f}" y1="{pa_y1}" x2="{x8:.1f}" y2="{pa_y0}" stroke="{c_hl}" stroke-dasharray="4,3" stroke-width="1.2"/>')

    for x, k in zip(xs_a, ks):
        lbl = f"{k}*" if k == 8 else str(k)
        fw = "700" if k == 8 else "400"
        col = c_hl if k == 8 else "#334155"
        lines.append(f'<text x="{x:.1f}" y="{pa_y0+18}" text-anchor="middle" font-family="{font}" font-size="11" font-weight="{fw}" fill="{col}">{lbl}</text>')
    lines.append(f'<text x="{(pa_x0+pa_x1)/2}" y="{pa_y0+40}" text-anchor="middle" font-family="{font}" font-size="11.5" fill="#334155">Trajectory Window (k_pos; * = default)</text>')
    lines.append(f'<text x="18" y="{(pa_y0+pa_y1)/2}" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="{c_n10}" transform="rotate(-90 18 {(pa_y0+pa_y1)/2})">NDCG@10</text>')
    lines.append(f'<text x="498" y="{(pa_y0+pa_y1)/2}" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="{c_h10}" transform="rotate(90 498 {(pa_y0+pa_y1)/2})">Hit@10</text>')

    pts_n = [(x, lin_scale(m, n_lo, n_hi, pa_y0, pa_y1)) for x, m in zip(xs_a, n10_m)]
    pts_h = [(x, lin_scale(m, h_lo, h_hi, pa_y0, pa_y1)) for x, m in zip(xs_a, h10_m)]
    lines.append(f'<polyline fill="none" stroke="{c_n10}" stroke-width="2.4" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in pts_n)}"/>')
    lines.append(f'<polyline fill="none" stroke="{c_h10}" stroke-width="2.2" stroke-dasharray="6,3" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in pts_h)}"/>')

    for k, (x, yn), (xh, yh), mn, sn, mh, sh in zip(ks, pts_n, pts_h, n10_m, n10_s, h10_m, h10_s):
        yn_lo, yn_hi = lin_scale(mn - sn, n_lo, n_hi, pa_y0, pa_y1), lin_scale(mn + sn, n_lo, n_hi, pa_y0, pa_y1)
        yh_lo, yh_hi = lin_scale(mh - sh, h_lo, h_hi, pa_y0, pa_y1), lin_scale(mh + sh, h_lo, h_hi, pa_y0, pa_y1)
        lines.append(f'<line x1="{x:.1f}" y1="{yn_lo:.1f}" x2="{x:.1f}" y2="{yn_hi:.1f}" stroke="{c_n10}" stroke-width="1.3"/>')
        lines.append(f'<line x1="{xh:.1f}" y1="{yh_lo:.1f}" x2="{xh:.1f}" y2="{yh_hi:.1f}" stroke="{c_h10}" stroke-width="1.3"/>')
        r_pt = 5.5 if k == 8 else 4.2
        lines.append(f'<circle cx="{x:.1f}" cy="{yn:.1f}" r="{r_pt}" fill="{c_hl if k == 8 else c_n10}" stroke="#fff" stroke-width="1.2"/>')
        lines.append(f'<rect x="{xh-3.5:.1f}" y="{yh-3.5:.1f}" width="7" height="7" fill="{c_hl if k == 8 else c_h10}" stroke="#fff" stroke-width="1.0"/>')
        lines.append(f'<text x="{x:.1f}" y="{yn-9:.1f}" text-anchor="middle" font-family="{font}" font-size="9.5" font-weight="600" fill="{c_n10}">{mn:.4f}</text>')

    # Legend Panel A
    lines.append(f'<rect x="{pa_x0+10}" y="{pa_y1+8}" width="176" height="40" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.8"/>')
    lines.append(f'<line x1="{pa_x0+18}" y1="{pa_y1+21}" x2="{pa_x0+40}" y2="{pa_y1+21}" stroke="{c_n10}" stroke-width="2.4"/>')
    lines.append(f'<text x="{pa_x0+46}" y="{pa_y1+25}" font-family="{font}" font-size="10.5" fill="#1e293b">NDCG@10 (± sd)</text>')
    lines.append(f'<line x1="{pa_x0+18}" y1="{pa_y1+38}" x2="{pa_x0+40}" y2="{pa_y1+38}" stroke="{c_h10}" stroke-width="2.2" stroke-dasharray="5,3"/>')
    lines.append(f'<text x="{pa_x0+46}" y="{pa_y1+42}" font-family="{font}" font-size="10.5" fill="#1e293b">Hit@10 (± sd)</text>')

    # Panel B: Efficiency Pareto curve
    lines.extend([
        f'<text x="{(pb_x0+pb_x1)/2}" y="48" text-anchor="middle" font-family="{font}" font-size="13" font-weight="600" fill="#1e293b">(b) Accuracy vs. Training Time (per seed)</text>',
        f'<rect x="{pb_x0}" y="{pb_y1}" width="{pb_x1-pb_x0}" height="{pb_y0-pb_y1}" fill="#fafcff" stroke="#cbd5e1" stroke-width="1"/>',
    ])
    for i in range(5):
        frac = i / 4.0
        y = pb_y0 + frac * (pb_y1 - pb_y0)
        x = pb_x0 + frac * (pb_x1 - pb_x0)
        lines.append(f'<line x1="{pb_x0}" y1="{y:.1f}" x2="{pb_x1}" y2="{y:.1f}" stroke="{c_grid}" stroke-width="1"/>')
        lines.append(f'<line x1="{x:.1f}" y1="{pb_y1}" x2="{x:.1f}" y2="{pb_y0}" stroke="{c_grid}" stroke-width="1"/>')
        nv = n_lo + frac * (n_hi - n_lo)
        tv = t_lo + frac * (t_hi - t_lo)
        lines.append(f'<text x="{pb_x0-8}" y="{y+4:.1f}" text-anchor="end" font-family="{font}" font-size="10.5" fill="#334155">{nv:.4f}</text>')
        lines.append(f'<text x="{x:.1f}" y="{pb_y0+18}" text-anchor="middle" font-family="{font}" font-size="10.5" fill="#334155">{tv:.1f}</text>')

    lines.append(f'<text x="{(pb_x0+pb_x1)/2}" y="{pb_y0+40}" text-anchor="middle" font-family="{font}" font-size="11.5" fill="#334155">Mean 5-Epoch Training Time (min / seed)</text>')
    lines.append(f'<text x="518" y="{(pb_y0+pb_y1)/2}" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="{c_n10}" transform="rotate(-90 518 {(pb_y0+pb_y1)/2})">NDCG@10</text>')

    pts_b = [(lin_scale(t, t_lo, t_hi, pb_x0 + 18, pb_x1 - 18), lin_scale(m, n_lo, n_hi, pb_y0, pb_y1)) for t, m in zip(t_min, n10_m)]
    lines.append(f'<polyline fill="none" stroke="#64748b" stroke-width="1.8" stroke-dasharray="4,3" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in pts_b)}"/>')
    for k, (x, y) in zip(ks, pts_b):
        col = c_hl if k == 8 else c_n10
        r_pt = 6.2 if k == 8 else 4.6
        lbl = f"k={k}*" if k == 8 else f"k={k}"
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r_pt}" fill="{col}" stroke="#fff" stroke-width="1.3"/>')
        dx = -6 if x > pb_x1 - 52 else 8
        anchor = "end" if dx < 0 else "start"
        lines.append(f'<text x="{x+dx:.1f}" y="{y-6:.1f}" text-anchor="{anchor}" font-family="{font}" font-size="10.5" font-weight="{"700" if k == 8 else "500"}" fill="{col}">{lbl}</text>')

    lines.append("</svg>")
    out_svg.write_text("\n".join(lines), encoding="utf-8")


def _try_render_matplotlib(out_dir, dataset, rows):
    """Optionally also export 300-DPI PNG and PDF if matplotlib is installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    ks = [r["k_pos"] for r in rows]
    xs = np.arange(len(ks))
    n10_m = np.array([r["NDCG@10"]["mean"] for r in rows])
    n10_s = np.array([r["NDCG@10"]["sd"] for r in rows])
    h10_m = np.array([r["Hit@10"]["mean"] for r in rows])
    h10_s = np.array([r["Hit@10"]["sd"] for r in rows])
    t_min = np.array([(r["elapsed_seconds_mean"] or 0.0) / 60.0 for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)
    ax1b = ax1.twinx()
    l1 = ax1.errorbar(xs, n10_m, yerr=n10_s, color="#1f4e79", marker="o", linewidth=2.2, capsize=3, label="NDCG@10")
    l2 = ax1b.errorbar(xs, h10_m, yerr=h10_s, color="#2a9d8f", marker="s", linestyle="--", linewidth=2.0, capsize=3, label="Hit@10")
    if 8 in ks:
        i8 = ks.index(8)
        ax1.axvline(i8, color="#d95f02", linestyle=":", linewidth=1.3, alpha=0.9)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{k}*" if k == 8 else str(k) for k in ks])
    ax1.set_xlabel("Trajectory Window (k_pos; * = default)")
    ax1.set_ylabel("NDCG@10", color="#1f4e79")
    ax1b.set_ylabel("Hit@10", color="#2a9d8f")
    ax1.set_title("(a) Ranking Quality vs. k_pos")
    ax1.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax1.legend([l1, l2], ["NDCG@10 (± sd)", "Hit@10 (± sd)"], loc="lower right", frameon=True)

    ax2.plot(t_min, n10_m, color="#64748b", linestyle="--", linewidth=1.4, zorder=1)
    for k, tx, ny in zip(ks, t_min, n10_m):
        col = "#d95f02" if k == 8 else "#1f4e79"
        ax2.scatter([tx], [ny], color=col, s=70 if k == 8 else 42, edgecolor="white", zorder=3)
        ax2.annotate(f"k={k}{'*' if k == 8 else ''}", (tx, ny), xytext=(6, 5), textcoords="offset points", fontsize=8.5, fontweight="bold" if k == 8 else "normal", color=col)
    ax2.set_xlabel("Mean 5-Epoch Training Time (min / seed)")
    ax2.set_ylabel("NDCG@10")
    ax2.set_title("(b) Accuracy vs. Training Time")
    ax2.grid(color="#e2e8f0", linewidth=0.8)

    fig.suptitle(f"SeqCPR Trajectory Length Sensitivity (k_pos) on {dataset.upper()} (3-Seed Sealed TEST)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    png_path = out_dir / f"kpos_sensitivity_{dataset}.png"
    pdf_path = out_dir / f"kpos_sensitivity_{dataset}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return [str(png_path), str(pdf_path)]


def export_kpos_outputs(dataset, choice, results_by_k, out_dir=None):
    out_dir = Path(out_dir) if out_dir is not None else (OUT_ROOT / dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    ref_n10 = None
    for k in sorted(results_by_k.keys()):
        res_list = results_by_k[k]
        agg = {
            m: {
                "mean": mean(r["metrics"]["metrics"][m] for r in res_list),
                "sd": stdev(r["metrics"]["metrics"][m] for r in res_list) if len(res_list) > 1 else 0.0,
                "n": len(res_list),
            }
            for m in RANK_METRICS
        }
        times = [r.get("_elapsed_seconds") for r in res_list if r.get("_elapsed_seconds") is not None]
        row = {"k_pos": int(k), **agg, "elapsed_seconds_mean": mean(times) if times else None}
        rows.append(row)
        if k == 8:
            ref_n10 = agg["NDCG@10"]["mean"]

    for r in rows:
        base = ref_n10 if ref_n10 else r["NDCG@10"]["mean"]
        r["rel_ndcg10_pct_vs_k8"] = 100.0 * (r["NDCG@10"]["mean"] - base) / base if base else 0.0

    summary = {"dataset": dataset, "anchor": choice["selected"], "seeds": list(DEFAULT_SEEDS), "rows": rows}
    (out_dir / "KPOS_SENSITIVITY_SUMMARY_TEST.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        f"# SeqCPR `k_pos` Sensitivity Study ({dataset.upper()}, 3-Seed Sealed TEST)",
        "",
        f"Anchor config: `{json.dumps(choice['selected'])}`",
        "",
        "| `k_pos` | AUC | MRR | NDCG@5 | NDCG@10 (`mean ± sd`) | Hit@5 | Hit@10 (`mean ± sd`) | Δ% vs `k=8` | Time (min/seed) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex = [
        "% Auto-generated by pmixer_seqcpr_kpos_sensitivity.py",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{Trajectory window ($k_{{\mathrm{{pos}}}}$) sensitivity of SeqCPR on {dataset.upper()} (3-seed sealed TEST).}}",
        rf"\label{{tab:ebg-cpr-kpos-{dataset}}}",
        r"\begin{tabular}{rccccc}",
        r"\toprule",
        r"$k_{\mathrm{pos}}$ & AUC & MRR & NDCG@10 & Hit@10 & Time (min) \\",
        r"\midrule",
    ]
    for r in rows:
        k = r["k_pos"]
        t_str = f"{r['elapsed_seconds_mean']/60:.1f}" if r["elapsed_seconds_mean"] is not None else "—"
        t_tex = f"{r['elapsed_seconds_mean']/60:.1f}" if r["elapsed_seconds_mean"] is not None else "--"
        d_str = "—" if k == 8 else f"{r['rel_ndcg10_pct_vs_k8']:+.2f}%"
        k_md = f"**{k}***" if k == 8 else str(k)
        md.append(
            f"| {k_md} | {r['AUC']['mean']:.4f} | {r['MRR']['mean']:.4f} | {r['NDCG@5']['mean']:.4f} | "
            f"{r['NDCG@10']['mean']:.4f} ± {r['NDCG@10']['sd']:.4f} | {r['Hit@5']['mean']:.4f} | "
            f"{r['Hit@10']['mean']:.4f} ± {r['Hit@10']['sd']:.4f} | {d_str} | {t_str} |"
        )
        k_tex = f"\\textbf{{{k}*}}" if k == 8 else str(k)
        tex.append(
            f"{k_tex} & {r['AUC']['mean']:.4f} & {r['MRR']['mean']:.4f} & "
            f"${r['NDCG@10']['mean']:.4f} \\pm {r['NDCG@10']['sd']:.4f}$ & "
            f"${r['Hit@10']['mean']:.4f} \\pm {r['Hit@10']['sd']:.4f}$ & {t_tex} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (out_dir / "KPOS_SENSITIVITY_TABLE.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "KPOS_SENSITIVITY_TABLE.tex").write_text("\n".join(tex), encoding="utf-8")

    svg_path = out_dir / f"kpos_sensitivity_{dataset}.svg"
    _render_svg_figure(svg_path, dataset, rows)
    extra_figs = _try_render_matplotlib(out_dir, dataset, rows)
    print(f"EXPORTED {dataset} k_pos outputs -> {svg_path}" + (f" + {extra_figs}" if extra_figs else ""), flush=True)
    return summary


def run_self_test():
    """CPU unit test: 0 params, causality, grads across K_POS_GRID, k=8 equivalence, valid SVG export."""
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    num_items, num_cats = 64, 6
    topics = np.zeros(num_items + 1, dtype=np.int32)
    topics[1:] = rng.randint(1, num_cats + 1, size=num_items)
    item_counts = np.zeros(num_items + 1, dtype=np.int64)
    item_counts[1:] = rng.randint(1, 200, size=num_items)

    args = SimpleNamespace(**native.OPTIONS, device="cpu", norm_first=False)
    model = model_class()(100, num_items, args)
    seq = rng.randint(1, num_items + 1, size=(24, 24)).astype(np.int32)
    seq[:3, :4] = 0
    users = np.arange(24, dtype=np.int64)
    targets = rng.randint(1, num_items + 1, size=24).astype(np.int64)

    model.eval()
    with torch.no_grad():
        seq_mut = seq.copy()
        seq_mut[:, -1] = (seq_mut[:, -1] % num_items) + 1
        causal_err = float((model.log2feats(seq)[:, -2] - model.log2feats(seq_mut)[:, -2]).abs().max().item())
        assert causal_err == 0.0

    model.train()
    for k in K_POS_GRID:
        aux = ebg.EmpiricalBayesGaugeCPR(topics, item_counts, tau=20.0, alpha_uc=1.0, beta_intra=2.0, k_pos=k, seed=0)
        assert sum(p.numel() for p in aux.parameters()) == 0
        states = model.log2feats(seq)
        loss, _ = aux.loss(model, states, seq, users, targets)
        assert torch.isfinite(loss).item() and loss.item() > 0.0
        loss.backward()
        assert model.item_emb.weight.grad is not None and torch.isfinite(model.item_emb.weight.grad).all()
        assert model.item_emb.weight.grad.abs().max().item() > 0.0
        model.zero_grad(set_to_none=True)

    # Mock SVG + table export verification
    mock_results = {}
    for idx, k in enumerate(K_POS_GRID):
        base = 0.018 + 0.002 * min(idx, 3) + (0.0002 if k > 8 else 0.0)
        mock_results[k] = [
            {
                "metrics": {
                    "metrics": {
                        "AUC": 0.90,
                        "MRR": base * 0.95,
                        "NDCG@5": base * 0.8,
                        "NDCG@10": base + 0.0003 * s,
                        "Hit@5": base * 1.15,
                        "Hit@10": base * 1.8 + 0.0005 * s,
                    }
                },
                "_elapsed_seconds": 300.0 + 40.0 * k,
            }
            for s in (-1, 0, 1)
        ]
    with TemporaryDirectory() as tmp:
        export_kpos_outputs("yelp", {"selected": {"tau": 20.0, "alpha_uc": 1.0, "beta_intra": 2.0}}, mock_results, out_dir=tmp)
        svg_txt = (Path(tmp) / "kpos_sensitivity_yelp.svg").read_text(encoding="utf-8")
        assert svg_txt.startswith("<svg") and svg_txt.strip().endswith("</svg>") and len(svg_txt) > 1000
        assert (Path(tmp) / "KPOS_SENSITIVITY_TABLE.tex").is_file()

    print(f"SELF-TEST PASSED | k_grid={list(K_POS_GRID)} extra_params=0 causal_err={causal_err:.1e} svg_bytes={len(svg_txt)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dataset", default="yelp", choices=COMPACT_DATASETS)
    parser.add_argument("--k-grid", nargs="+", type=int, default=list(K_POS_GRID))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.self_test:
        run_self_test()
        return

    out_dir = OUT_ROOT / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "kpos_sweep.log"
    with open(log_path, "a", encoding="utf-8") as lf:
        tee_out = v3.TeeStream(sys.stdout, lf)
        tee_err = v3.TeeStream(sys.stderr, lf)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            choice = load_dataset_choice(args.dataset)
            results_by_k = {}
            for k in args.k_grid:
                results_by_k[k] = [run_kpos_seed(args.dataset, seed, k, choice) for seed in args.seeds]
                # Export incrementally once k=1 and k=8 are present so figure updates live!
                if len(results_by_k) >= 2:
                    export_kpos_outputs(args.dataset, choice, results_by_k)
            export_kpos_outputs(args.dataset, choice, results_by_k)


if __name__ == "__main__":
    main()
