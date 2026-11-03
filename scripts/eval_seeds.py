"""
scripts/eval_seeds.py
=====================

Evaluate every seed run of each baseline on the test split and report
mean ± std (sample std, N-1) of test IoU and F1.

Which runs count as a baseline's seeds:
  - seed 42 = the reference run named in experiments/metrics/training_metrics.json
    (the run behind the paper's Table), if that baseline is listed there;
  - every run dir named  <timestamp>_<baseline>_s<seed>  (from train.py --seed).

Usage::

    python scripts/eval_seeds.py                       # all baselines
    python scripts/eval_seeds.py --baseline s2_unet    # one baseline
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import _discover_baselines, evaluate_one, settings  # noqa: E402


def _seed_runs(baseline: str) -> dict[int, str]:
    """Return {seed: run_id} for one baseline."""
    runs: dict[int, str] = {}
    ref = settings.project_root / "experiments" / "metrics" / "training_metrics.json"
    if ref.exists():
        listed = json.loads(ref.read_text())["baselines"].get(baseline)
        if listed:
            runs[42] = listed["run_name"]
    out = settings.project_root / "outputs" / "baselines"
    pat = re.compile(rf"_{re.escape(baseline)}_s(\d+)$")
    for d in sorted(out.glob(f"*_{baseline}_s*")):
        m = pat.search(d.name)
        if m:
            runs[int(m.group(1))] = d.name   # sorted => latest wins on repeats
    return runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--report", type=Path,
                    default=Path("outputs/seed_sweep.json"))
    args = ap.parse_args()

    baselines = [args.baseline] if args.baseline else _discover_baselines()
    rows, summary = [], {}
    for b in baselines:
        for seed, run_id in sorted(_seed_runs(b).items()):
            r = evaluate_one(b, run_id=run_id)
            r["seed"] = seed
            rows.append(r)
        ious = [r["test_iou"] for r in rows if r["baseline"] == b]
        f1s = [r["test_f1"] for r in rows if r["baseline"] == b]
        if ious:
            sd = (lambda v: statistics.stdev(v) if len(v) > 1 else float("nan"))
            summary[b] = {
                "n": len(ious),
                "iou_mean": statistics.mean(ious), "iou_std": sd(ious),
                "iou_min": min(ious), "iou_max": max(ious),
                "f1_mean": statistics.mean(f1s), "f1_std": sd(f1s),
            }

    print(f"\n{'baseline':24s} {'n':>2s}  {'IoU mean ± std':>18s}  {'min':>6s}  {'max':>6s}  {'F1 mean ± std':>18s}")
    for b, s in summary.items():
        print(f"{b:24s} {s['n']:2d}  {s['iou_mean']:.4f} ± {s['iou_std']:.4f}  "
              f"{s['iou_min']:.4f}  {s['iou_max']:.4f}  {s['f1_mean']:.4f} ± {s['f1_std']:.4f}")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"runs": rows, "summary": summary},
                                      indent=2, default=str))
    print(f"\nWrote {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
