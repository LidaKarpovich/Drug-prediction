"""Stage 2: as-of-note correction, 60k training patients, matched 3-fold NN/XGBoost comparison.

One-off CPU job, resumable after completed folds. No original test arrays or test metrics are used.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

from note_availability import build_times, clean_flat, clean_nn
from prepare_development_subset import prepare


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "baseline": [],
    "own_drug": ["--class-local-width", "16"],
    "own_drug_balanced": ["--class-local-width", "16", "--class-balance-power", "0.5"],
    "resnet_own_drug_balanced": ["--backbone", "resnet", "--class-local-width", "16",
                                "--class-balance-power", "0.5"],
}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def finished_folds(path, count, model):
    if not path.exists():
        return False
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keys = [(row["strategy"], int(row["seed"]), int(row["fold"])) for row in rows]
    expected = {(model, 42, i) for i in range(1, count + 1)}
    if len(keys) != len(set(keys)) or not set(keys) <= expected:
        raise ValueError(f"Unexpected or duplicate folds in {path}")
    return set(keys) == expected


def summarise(out):
    rows = []
    for name in [*VARIANTS, "xgboost"]:
        file = out / name / ("xgb_cv_raw.csv" if name == "xgboost" else "cv_raw.csv")
        if not file.exists():
            continue
        with file.open() as f:
            folds = list(csv.DictReader(f))
        if not folds:
            continue
        row = dict(model=name, folds=len(folds))
        for metric in ["val_auc", "val_f1_t", "val_r2_drug_macro"]:
            values = [float(r[metric]) for r in folds]
            row[metric] = statistics.mean(values)
            row[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        rows.append(row)
    if rows:
        with (out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run(args):
    os.chdir(ROOT)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    def status(stage, **extra):
        record = dict(stage=stage, changed_at_utc=stamp(), pid=os.getpid(), **extra)
        (args.out / "status.json").write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)

    try:
        spec = dict(patients=args.patients, folds=args.folds, epochs=args.epochs, threads=args.threads,
                    seed=42, variants=VARIANTS, final_test=False,
                    notes_policy="latest storetime of any prior discharge note <= current admission",
                    nn_source="data/ds11n2_adm24_300.npz", xgb_source="data/ds9nagg2_adm24_300.npz")
        plan_path = args.out / "plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text())["spec"] != spec:
            raise ValueError("Existing stage plan differs; use a new output directory")
        if not plan_path.exists():
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (ROOT / "src").glob("*.py")}
            plan_path.write_text(json.dumps(dict(created_at_utc=stamp(), spec=spec, source_sha256=hashes), indent=2))
        with (args.out / "launch_history.jsonl").open("a") as f:
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (ROOT / "src").glob("*.py")}
            f.write(json.dumps(dict(started_at_utc=stamp(), pid=os.getpid(), source_sha256=hashes)) + "\n")

        stem = f"data/stage2_dev{args.patients}"
        nn_raw, xgb_raw = Path(stem + "_nn_raw.npz"), Path(stem + "_xgb_raw.npz")
        nn_clean, xgb_clean = Path(stem + "_nn_asof.npz"), Path(stem + "_xgb_asof.npz")
        times = Path("data/mimic_note_times_v1.npz")
        status("preparing_timestamps")
        source = Path.home() / "physionet.org/files"
        build_times(times, source / "mimiciv/3.1/hosp/admissions.csv.gz",
                    source / "mimic-iv-note/2.2/note/discharge.csv.gz")
        for source_path, output in [(spec["nn_source"], nn_raw), (spec["xgb_source"], xgb_raw)]:
            if not output.exists():
                status("preparing_training_subset", output=str(output))
                prepare(Path(source_path), output, args.patients)
        if not nn_clean.exists():
            status("filtering_unavailable_notes_nn")
            clean_nn(nn_raw, nn_clean, times)
        if not xgb_clean.exists():
            status("aligning_corrected_note_inputs_xgb")
            clean_flat(xgb_raw, xgb_clean, nn_clean)

        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                   OPENBLAS_NUM_THREADS=str(args.threads))
        common = [sys.executable, "src/train_nn.py", "--data", str(nn_clean),
                  "--strategies", "joint_curriculum", "--seeds", "42", "--patients", "0",
                  "--k-folds", str(args.folds), "--no-test", "--arch", "wide", "--normalize-doses",
                  "--dose-prior-init", "--dose-prior-onehot", "10", "--note-prior", "--history",
                  "--history-len", "5", "--class-skip", "--bin-numeric", "8", "--hidden", "1024", "512", "256",
                  "--num-experts", "16", "--lr", "0.0003", "--dropout", "0.2", "--batch-size", "512",
                  "--weight-decay", "0.001", "--lambda-reg", "0.1", "--patience", "100",
                  "--epoch-scale", str(args.epochs / 60), "--per-drug-es", "--verbose", "--resume"]
        for name, flags in VARIANTS.items():
            out = args.out / name
            out.mkdir(exist_ok=True)
            if not finished_folds(out / "cv_raw.csv", args.folds, "joint_curriculum"):
                status("training_nn", variant=name)
                with (out / "nn.log").open("a") as log:
                    subprocess.run(common + flags + ["--out", str(out)], env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
            summarise(args.out)
        out = args.out / "xgboost"
        out.mkdir(exist_ok=True)
        if not finished_folds(out / "xgb_cv_raw.csv", args.folds, "xgboost_baseline"):
            status("training_xgboost")
            command = [sys.executable, "src/train_xgb.py", "--data", str(xgb_clean), "--seeds", "42",
                       "--patients", "0", "--k-folds", str(args.folds), "--no-test", "--jobs", str(args.threads),
                       "--params-json", "results/xgb_tune/best_params.json", "--resume", "--out", str(out)]
            with (out / "xgb.log").open("a") as log:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        summarise(args.out)
        status("completed")
    except Exception as error:
        status("failed", error=str(error))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/stage2_asof_60k_20261130"))
    parser.add_argument("--patients", type=int, default=60000)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
