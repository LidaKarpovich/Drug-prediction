"""Controlled training-only ablation of optional prescription heads; no final test evaluation."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from datetime import datetime, timezone


VARIANTS = {
    "baseline": [],
    "own_drug": ["--class-local-width", "16"],
    "balanced": ["--class-balance-power", "0.5"],
    "own_drug_balanced": ["--class-local-width", "16", "--class-balance-power", "0.5"],
    "resnet": ["--backbone", "resnet"],
    "resnet_own_drug_balanced": ["--backbone", "resnet", "--class-local-width", "16",
                                "--class-balance-power", "0.5"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS),
                        default=["baseline", "own_drug", "balanced", "own_drug_balanced"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    common = [sys.executable, "src/train_nn.py", "--data", args.data,
              "--strategies", "joint_curriculum", "--seeds", "42", "--patients", "0",
              "--k-folds", str(args.folds), "--no-test", "--arch", "wide", "--normalize-doses",
              "--dose-prior-init", "--dose-prior-onehot", "10", "--note-prior",
              "--history", "--history-len", "5", "--class-skip", "--bin-numeric", "8",
              "--hidden", "1024", "512", "256", "--num-experts", "16", "--lr", "0.0003",
              "--dropout", "0.2", "--batch-size", "512", "--weight-decay", "0.001",
              "--lambda-reg", "0.1", "--patience", "100", "--epoch-scale", str(args.epochs / 60),
              "--per-drug-es", "--verbose"]
    plan = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                purpose="Screen prescription changes on training CV; never select on test metrics",
                common_command=common, variants={k: VARIANTS[k] for k in args.variants}, threads=args.threads,
                primary_metric="val_auc", secondary_metrics=["val_f1_t", "val_r2_drug_macro"])
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2))
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads))
    rows = []
    for name in args.variants:
        flags = VARIANTS[name]
        out = args.out / name
        out.mkdir(exist_ok=True)
        if (out / "cv_raw.csv").exists():
            raise FileExistsError(f"Refusing to mix a previous pilot with this run: {out}")
        print(f"Starting {name}", flush=True)
        with (out / "nn.log").open("w") as log:
            subprocess.run(common + flags + ["--out", str(out)], env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        with (out / "cv_raw.csv").open() as f:
            folds = list(csv.DictReader(f))
        row = dict(variant=name, folds=len(folds))
        for metric in ("val_auc", "val_f1_t", "val_r2_drug_macro"):
            values = [float(r[metric]) for r in folds]
            row[metric] = statistics.mean(values)
            row[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else 0
        rows.append(row)
        with (args.out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(row), flush=True)
    print("All training-only pilots completed", flush=True)


if __name__ == "__main__":
    main()
