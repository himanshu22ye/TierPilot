import hashlib
import json
import random
import unicodedata
from pathlib import Path

import yaml

from .scoring import parse_answer


def split_rows(train, test, seed, sizes=(2000, 300, 200, 500)):
    n_train, n_val, n_pilot, n_fallback = sizes
    rng = random.Random(seed)
    seen, excluded, records = {}, {}, {}

    def collect(rows, source):
        ids = []
        for i, row in enumerate(rows):
            key = f"{source}-{i}"
            question = row["question"].strip()
            normalized = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
            if not normalized:
                raise ValueError(f"Empty question {key}")
            if source == "train" and normalized in seen:
                excluded[key] = seen[normalized]
                continue
            seen[normalized] = key
            ids.append(key)
            records[key] = row
        return ids

    # Reserve official test first so a matching training row is always excluded.
    test_ids = collect(test, "test")
    pool = collect(train, "train")
    if len(pool) < n_train + n_val or n_pilot > n_train or n_fallback > len(test_ids):
        raise ValueError("Insufficient unique examples for requested splits")
    rng.shuffle(pool)
    training = pool[n_val:n_val + n_train]
    splits = dict(test=test_ids, fallback=rng.sample(test_ids, n_fallback),
                  validation=pool[:n_val], train=training, pilot=training[:n_pilot])
    questions, references = [], []
    for split in ("test", "validation", "train"):
        for key in splits[split]:
            row = records[key]
            answer = parse_answer(row["answer"].rsplit("####", 1)[-1])
            if answer is None:
                raise ValueError(f"Invalid reference {key}")
            identity = dict(dataset="gsm8k", question_id=key)
            questions.append(dict(**identity, split=split, question=row["question"]))
            references.append(dict(**identity, reference=answer))
    return splits, excluded, questions, references


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def read_rows(root, filename):
    import pyarrow.parquet as pq

    manifest = json.loads((root / "splits.json").read_text())
    rows = pq.read_table(root / filename).to_pylist()
    if digest(rows) != manifest[filename]:
        raise ValueError(f"Reserved data changed: {filename}")
    return rows


def prepare(root):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    seed = yaml.safe_load(Path("configs/experiment.yaml").read_text(encoding="utf8"))["seed"]
    config = yaml.safe_load(Path("configs/pilot.yaml").read_text(encoding="utf8"))
    name = config["dataset"]
    revision = config["dataset_revision"]
    path = root / "splits.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if (saved["dataset"], saved["seed"]) != (name, seed):
            raise ValueError("Dataset or seed changed. Use a new run directory.")
        if saved["revision"] != revision:
            raise ValueError("Different dataset revision. Use a new run directory.")
        files = [root / "questions.parquet", root / "references.parquet"]
        if all(file.exists() for file in files):
            for file in files:
                read_rows(root, file.name)
            return {key: len(ids) for key, ids in saved["splits"].items()}
    from datasets import load_dataset

    ds = load_dataset(name, "main", revision=revision)
    if len(ds["test"]) != 1319:
        raise ValueError("Unexpected GSM8K test size")
    splits, excluded, questions, refs = split_rows(ds["train"], ds["test"], seed)
    manifest = dict(dataset=name, revision=revision, seed=seed, splits=splits, excluded=excluded)
    for filename, rows in [("questions.parquet", questions), ("references.parquet", refs)]:
        path_out = root / filename
        manifest[filename] = digest(rows)
        if path.exists() and saved[filename] != manifest[filename]:
            raise ValueError("Reserved dataset changed")
        if not path_out.exists() or pq.read_table(path_out).to_pylist() != rows:
            pq.write_table(pa.Table.from_pylist(rows), path_out)
    if path.exists() and saved != manifest:
        raise ValueError("Reserved split mismatch")
    if not path.exists():
        path.write_bytes(json.dumps(manifest, indent=2).encode())
    return {key: len(ids) for key, ids in splits.items()}


if __name__ == "__main__":
    print(prepare("data/pilot"))
