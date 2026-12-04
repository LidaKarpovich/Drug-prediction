"""Inventory saved experiment metrics, without reading patient records or changing results.

Run from the project root:
    python src/audit_runs.py --out results/audit_20261130
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


METRICS = ("auc", "f1", "f1_t", "r2_drug_macro", "level_acc", "level_f1", "level_macro_f1")


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def read_rows(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if any(None in r for r in rows):
        raise ValueError("Rows have more values than the header")
    return rows


def run_context(directory):
    logs = sorted(set(directory.glob("*.log")))
    snippets = []
    for p in logs:
        content = p.read_text(errors="replace")
        snippets.extend(line for line in content.splitlines() if
                        line.startswith(("Данные:", "arch=", "inner val=", "Стратегии:", "=====")))
    headers = "\n".join(snippets)
    datasets = re.findall(r"Данные:\s*([^|\n]+?\.npz)\s*\|", headers)
    test_sizes = re.findall(r"Финальный тест[^:\n]*:\s*(\d+)", headers)
    config = directory / "run_config.json"
    result = dict(dataset=datasets[-1].strip() if datasets else "",
                  test_admissions=int(test_sizes[-1]) if test_sizes else None,
                  log_context=snippets,
                  cv_selection_protocol="legacy-unrecorded")
    if config.exists():
        result["run_config"] = json.loads(config.read_text())
        result["cv_selection_protocol"] = result["run_config"].get("cv_selection_protocol", "unknown")
    return result


def audit(roots, out):
    out.mkdir(parents=True, exist_ok=True)
    records, errors, contexts = [], [], {}
    files = sorted({p for root in roots if root.exists() for p in root.rglob("*.csv")
                    if (p.name.endswith("test_metrics.csv") or p.name.endswith("cv_raw.csv"))
                    and out not in p.parents})
    for path in files:
        try:
            rows = read_rows(path)
            context = contexts.setdefault(str(path.parent), run_context(path.parent))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            groups = {}
            if path.name.endswith("cv_raw.csv"):
                for row in rows:
                    groups.setdefault((row.get("strategy", "unknown"), row.get("seed", "")), []).append(row)
            else:
                for i, row in enumerate(rows):
                    groups[(row.get("model", row.get("", f"row-{i}")), "")] = [row]
            is_cv = path.name.endswith("cv_raw.csv")
            for (model, seed), group in groups.items():
                record = dict(run=str(path.parent), artifact=str(path), artifact_sha256=digest,
                              evaluation="cv" if is_cv else "test", model=model, seed=seed,
                              folds=len(group) if is_cv else None,
                              dataset=context["dataset"], test_admissions=context["test_admissions"],
                              cv_selection_protocol=context["cv_selection_protocol"])
                for metric in METRICS:
                    key = f"val_{metric}" if is_cv else metric
                    vals = [v for r in group if (v := number(r.get(key))) is not None]
                    record[metric] = statistics.mean(vals) if vals else None
                    if is_cv:
                        record[f"{metric}_fold_sd"] = statistics.stdev(vals) if len(vals) > 1 else None
                records.append(record)
        except Exception as e:
            errors.append(dict(artifact=str(path), error=f"{type(e).__name__}: {e}"))
    keys = list(dict.fromkeys(k for r in records for k in r))
    with (out / "metrics_registry.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(records)
    manifest = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                    artifact_files=len(files), records=len(records), contexts=contexts, errors=errors)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps(dict(artifact_files=len(files), metric_records=len(records),
                          runs=len(contexts), errors=errors, output=str(out)), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit([Path("results"), Path("archive/old_results")], args.out)
