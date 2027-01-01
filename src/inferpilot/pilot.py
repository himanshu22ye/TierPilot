import csv
import hashlib
import json
import random
import shutil
from pathlib import Path
from statistics import mean

from .data import read_rows
from .inference import KINDS, pilot_questions, save_json, validate, write_shards
from .scoring import parse_answer


def error_auc(features, errors, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    folds = min(5, sum(errors), len(errors) - sum(errors))
    if folds < 2:
        return None
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    scores = cross_val_predict(model, features, errors, cv=cv, method="predict_proba")
    return float(roc_auc_score(errors, scores[:, 1]))


def cost(row):
    return row["parameters"] * (row["input_tokens"] + row["output_tokens"])


def oracle(pairs):
    """Start with the cheaper answer, then buy the cheapest useful switches."""
    base_cost = correct = large_cost = target = 0
    upgrades = []
    for small, large in pairs:
        target += large[1]
        large_cost += large[0]
        cheap, other = sorted([small, large], key=lambda item: item[0])
        base_cost += cheap[0]
        correct += cheap[1]
        if not cheap[1] and other[1]:
            upgrades.append(other[0] - cheap[0])
    extra = sum(sorted(upgrades)[:max(0, target - correct)])
    return dict(min_cost_ratio_at_large_accuracy=(base_cost + extra) / large_cost,
                max_accuracy=(correct + len(upgrades)) / len(pairs))


def summarize(index, refs, seed):
    features, verified, errors, pairs = [], [], [], []
    for key, reference in refs.items():
        small, verify, large = [index[key, kind] for kind in KINDS]
        ok = small["parsed"] == reference
        errors.append(int(not ok))
        pairs.append(((cost(small), ok), (cost(large), large["parsed"] == reference)))
        signals = [small[k] for k in ("input_tokens", "output_tokens", "mean_logprob",
                                      "parse_failed", "truncated")]
        features.append(signals)
        valid = not (small["parse_failed"] or verify["parse_failed"])
        verified.append(signals + [valid, valid and small["parsed"] == verify["parsed"]])

    stats = {}
    for kind in KINDS:
        rows = [index[key, kind] for key in refs]
        stats[kind] = dict(accuracy=mean(r["parsed"] == refs[r["question_id"]] for r in rows),
                           mean_raw_cost=mean(map(cost, rows)),
                           parse_failures=sum(r["parse_failed"] for r in rows),
                           truncations=sum(r["truncated"] for r in rows),
                           seconds=sum(r["seconds"] for r in rows))
    for values in stats.values():
        values["mean_relative_cost"] = values["mean_raw_cost"] / stats["large"]["mean_raw_cost"]
    elapsed = sum(v["seconds"] for v in stats.values())
    return dict(questions=len(refs), generations=stats, oracle=oracle(pairs),
                gap_pp=100 * (stats["large"]["accuracy"] - stats["small"]["accuracy"]),
                small_error_auc=error_auc(features, errors, seed),
                verified_error_auc=error_auc(verified, errors, seed),
                generation_seconds=elapsed,
                estimated_gpu_hours={str(n): elapsed / len(refs) * n / 3600 * 1.3
                                     for n in (3619, 2819, 2000)})


def reparse(row):
    row["parsed"] = parse_answer(row["text"], truncated=row["truncated"])
    row["parse_failed"] = row["parsed"] is None


def preview_stats(rows, refs):
    if len(rows) != len(refs) or {r["question_id"] for r in rows} != refs.keys():
        raise ValueError("Incomplete or duplicate preview outputs")
    return dict(correct=sum(r["parsed"] == refs[r["question_id"]] for r in rows),
                missing=sum(r["parse_failed"] for r in rows),
                truncated=sum(r["truncated"] for r in rows),
                mean_tokens=round(mean(r["output_tokens"] for r in rows), 1),
                seconds=round(sum(r["seconds"] for r in rows), 2),
                mean_cost=mean(map(cost, rows)))


def batch_summary(root):
    """Screen the first 25 pilot questions without scoring the rest of the split."""
    keys = list(pilot_questions(root))[:25]
    refs = {r["question_id"]: r["reference"] for r in read_rows(root, "references.parquet")
            if r["question_id"] in keys}
    run = json.loads((root / "manifest.json").read_text())
    if hashlib.sha256((root / "splits.json").read_bytes()).hexdigest() != run["splits_sha256"]:
        raise ValueError("Wrong split manifest")
    result = dict(questions=len(keys), run=run, keys=keys)
    for kind in KINDS:
        rows = []
        for key in keys:
            row = json.loads((root / "checkpoints" / f"{key}-{kind}.json").read_text())
            validate(row, key, kind, run["config_id"])
            rows.append(row)
        result[kind] = preview_stats(rows, refs)
    seconds = sum(result[k]["seconds"] for k in KINDS)
    result["estimated_gpu_hours_3619"] = round(seconds / len(keys) * 3619 / 3600 * 1.3, 2)
    save_json(root / "batch_summary.json", result)
    return result


def report(root):
    import pyarrow.parquet as pq

    root = Path(root)
    questions = pilot_questions(root)
    run = json.loads((root / "manifest.json").read_text())
    split = (root / "splits.json").read_bytes()
    if run["splits_sha256"] != hashlib.sha256(split).hexdigest():
        raise ValueError("Wrong split manifest")
    rows = read_rows(root, "references.parquet")
    refs = {r["question_id"]: r["reference"] for r in rows if r["question_id"] in questions}
    if refs.keys() != questions.keys():
        raise ValueError("Incomplete pilot references")
    index = {}
    for path in sorted((root / "generations").glob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            key, kind = row["question_id"], row["generation_type"]
            if key not in questions or kind not in KINDS or (key, kind) in index:
                raise ValueError(f"Unexpected or duplicate generation {key} {kind}")
            validate(row, key, kind, run["config_id"])
            index[key, kind] = row
    if len(index) != len(questions) * len(KINDS):
        raise ValueError("Incomplete pilot. Resume generation before scoring.")

    result = summarize(index, refs, run["seed"])
    result["config_id"] = run["config_id"]
    failures = root / "failures.jsonl"
    result["technical_failures"] = len(failures.read_text().splitlines()) if failures.exists() else 0
    save_json(root / "results.json", result)
    with (root / "review.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "question", "reference", "kind", "text", "parsed", "correct", "truncated"])
        for key in random.Random(run["seed"]).sample(list(questions), 30):
            for kind in KINDS:
                row = index[key, kind]
                writer.writerow([key, questions[key], refs[key], kind, row["text"], row["parsed"],
                                 row["parsed"] == refs[key], row["truncated"]])
    return result


def rescore(root):
    """Rebuild derived fields from the original calls without changing the GPU run."""
    root = Path(root)
    keys = list(pilot_questions(root))
    run = json.loads((root / "manifest.json").read_text())
    original = run.pop("config_id")
    if hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest() != original:
        raise ValueError("Invalid original configuration")
    run["generation_config_id"] = original
    run["scoring_sha256"] = hashlib.sha256(Path(__file__).with_name("scoring.py").read_bytes()).hexdigest()
    run["config_id"] = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
    out = root.with_name("pilot_rescored")
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    for name in ("questions.parquet", "references.parquet", "splits.json", "failures.jsonl"):
        if (root / name).exists():
            shutil.copyfile(root / name, out / name)
    for key in keys:
        for kind in KINDS:
            name = f"{key}-{kind}.json"
            row = json.loads((root / "checkpoints" / name).read_text())
            reparse(row)
            validate(row, key, kind, original)
            row["config_id"] = run["config_id"]
            save_json(out / "checkpoints" / name, row)
    save_json(out / "manifest.json", run)
    write_shards(out, keys, run)
    return report(out)


if __name__ == "__main__":
    print(json.dumps(rescore("data/pilot"), indent=2))
