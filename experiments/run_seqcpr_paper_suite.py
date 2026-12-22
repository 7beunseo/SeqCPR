"""Single-slot sequential GPU orchestrator for SeqCPR paper ablation & 5-dataset x 5-backbone suite."""

from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pmixer_sh_cpr_run as v3


LOG_PATH = HERE / "ebg_cpr_paper_suite.log"

STAGES = (
    (
        "Stage 1: Ablation Study (Sports, Beauty, Yelp)",
        [sys.executable, "-u", str(HERE / "pmixer_seqcpr_ablation.py"), "--datasets", "sports", "beauty", "yelp"],
    ),
    (
        "Stage 2: Native Backbones (KuaiRand-Pure: GRU4Rec, CORE, DIN, DIEN)",
        [
            sys.executable,
            "-u",
            str(HERE / "native_seqcpr_run.py"),
            "--cells",
            "kuairand/gru4rec",
            "kuairand/core",
            "kuairand/din",
            "kuairand/dien",
        ],
    ),
    (
        "Stage 3: Ablation Study (ML-1M, KuaiRand-Pure)",
        [sys.executable, "-u", str(HERE / "pmixer_seqcpr_ablation.py"), "--datasets", "ml1m", "kuairand"],
    ),
    (
        "Stage 4: Native Backbones (ML-1M, Beauty, Sports, Yelp x GRU4Rec, CORE, DIN, DIEN)",
        [
            sys.executable,
            "-u",
            str(HERE / "native_seqcpr_run.py"),
            "--cells",
            "ml1m/gru4rec",
            "ml1m/core",
            "ml1m/din",
            "ml1m/dien",
            "beauty/gru4rec",
            "beauty/core",
            "sports/gru4rec",
            "sports/core",
            "yelp/gru4rec",
            "yelp/core",
            "beauty/din",
            "beauty/dien",
            "sports/din",
            "sports/dien",
            "yelp/din",
            "yelp/dien",
        ],
    ),
)


def main():
    with open(LOG_PATH, "a", encoding="utf-8") as lf:
        tee_out = v3.TeeStream(sys.stdout, lf)
        tee_err = v3.TeeStream(sys.stderr, lf)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            for idx, (label, cmd) in enumerate(STAGES, 1):
                print(f"\n================ [{idx}/{len(STAGES)}] {label} ================", flush=True)
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"{label} failed with exit code {proc.returncode}")
                print(f"================ [{idx}/{len(STAGES)}] COMPLETED ================", flush=True)


if __name__ == "__main__":
    main()
