import hashlib
import json
import math
import time
from pathlib import Path

import yaml

from .data import read_rows
from .scoring import parse_answer

KINDS = ("small", "verify", "large")


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def pilot_questions(root):
    split = json.loads((root / "splits.json").read_text())
    rows = read_rows(root, "questions.parquet")
    train = {r["question_id"]: r["question"] for r in rows if r["split"] == "train"}
    pilot = split["splits"]["pilot"]
    reserved = set(split["splits"]["test"] + split["splits"]["validation"])
    if (len(set(pilot)) != 200 or pilot != split["splits"]["train"][:200]
            or reserved.intersection(pilot)):
        raise ValueError("Invalid pilot IDs")
    return {key: train[key] for key in pilot}


def lock_run(root, batch_size):
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime before running inference")
    config = yaml.safe_load(Path("configs/pilot.yaml").read_text(encoding="utf8"))
    splits = (root / "splits.json").read_bytes()
    path = root / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else None
    revisions = config.pop("revisions")
    revision = config.pop("dataset_revision")
    split = json.loads(splits)
    if revision != split["revision"] or config["dataset"] != split["dataset"]:
        raise ValueError("Reserved dataset differs from pilot config")
    settings = dict(config=config, revisions=revisions, seed=split["seed"],
                    dataset_revision=revision,
                    splits_sha256=hashlib.sha256(splits).hexdigest(),
                    hardware=torch.cuda.get_device_name(), dtype="float16", batch_size=batch_size, verify_batch_size=1,
                    torch=torch.__version__, transformers=transformers.__version__,
                    decoding="greedy small/large, verify top_p=1 top_k=0",
                    source=hashlib.sha256(Path(__file__).read_bytes() +
                                         Path(__file__).with_name("scoring.py").read_bytes()).hexdigest())
    settings["config_id"] = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if old and old != settings:
        raise ValueError("Incompatible run. Restore the original settings or use a new folder.")
    if not old:
        save_json(path, settings)
    return settings


def output_length(tokens, eos):
    """Include the first stop token, excluding any padding after it."""
    stops = eos if isinstance(eos, list) else [eos]
    for i, token in enumerate(tokens, 1):
        if token in stops:
            return i, True
    return len(tokens), False


def generate_batch(model, tokenizer, questions, keys, kind, run):
    import torch
    from transformers import GenerationConfig

    cfg = run["config"]
    if kind == "verify" and len(keys) != 1:
        raise ValueError("Sampled verification requires one question per seed")
    texts = []
    for key in keys:
        messages = [{"role": "user", "content": cfg["prompt"] + "\n" + questions[key]}]
        texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    inputs = tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
    input_lengths = inputs.attention_mask.sum(dim=1).tolist()
    start = inputs.input_ids.size(1)
    options = dict(max_new_tokens=cfg["max_new_tokens"], do_sample=kind == "verify",
                   eos_token_id=model.generation_config.eos_token_id,
                   pad_token_id=tokenizer.pad_token_id, return_dict_in_generate=True,
                   output_logits=True)
    if kind == "verify":
        torch.manual_seed(run["seed"] + int(keys[0].split("-")[-1]))
        options.update(temperature=cfg["temperature"], top_k=0, top_p=1.0)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    before = time.perf_counter()
    with torch.inference_mode():
        result = model.generate(**inputs, generation_config=GenerationConfig(**options))
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - before
    tokens = result.sequences[:, start:].tolist()
    with torch.inference_mode():
        logp = model.compute_transition_scores(result.sequences, result.logits, normalize_logits=True)
    rows = []
    for i, key in enumerate(keys):
        length, ended = output_length(tokens[i], options["eos_token_id"])
        answer = tokenizer.decode(tokens[i][:length], skip_special_tokens=True)
        truncated = length == cfg["max_new_tokens"] and not ended
        parsed = parse_answer(answer, truncated=truncated)
        rows.append(dict(
            dataset="gsm8k", question_id=key, generation_type=kind, config_id=run["config_id"],
            text=answer, parsed=parsed, parse_failed=parsed is None, truncated=truncated,
            input_tokens=input_lengths[i], output_tokens=length,
            mean_logprob=logp[i, :length].float().mean().item(),
            # Allocate batch time once for throughput estimates, never as request latency.
            seconds=seconds / len(keys), batch_count=len(keys), parameters=model.num_parameters()))
    return rows


def validate(row, key, kind, config_id):
    if (row["dataset"], row["question_id"], row["generation_type"], row["config_id"]) != (
            "gsm8k", key, kind, config_id):
        raise ValueError("Wrong generation key or incompatible config")
    if row["parsed"] != parse_answer(row["text"], truncated=row["truncated"]) or row["parse_failed"] != (row["parsed"] is None):
        raise ValueError("Inconsistent parsed answer")
    if (not isinstance(row["truncated"], bool) or not math.isfinite(row["mean_logprob"])
            or not math.isfinite(row["seconds"]) or row["seconds"] <= 0
            or min(row["input_tokens"], row["output_tokens"], row["parameters"]) <= 0):
        raise ValueError("Invalid generation statistics")


def run_pilot(root, count=2, batch_size=1):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if count not in (2, 25, 200) or batch_size not in (1, 2, 4):
        raise ValueError("Use 2, 25 or 200 questions and batch size 1, 2 or 4")
    root = Path(root)
    questions = pilot_questions(root)
    run = lock_run(root, batch_size)
    keys = list(questions)[:count]
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for role, name in run["config"]["models"].items():
        revision = run["revisions"][role]
        model = None
        kinds = ("small", "verify") if role == "small" else ("large",)
        for kind in kinds:
            missing = []
            for key in keys:
                path = checkpoints / f"{key}-{kind}.json"
                if path.exists():
                    validate(json.loads(path.read_text()), key, kind, run["config_id"])
                else:
                    missing.append(key)
            if missing and model is None:
                tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
                model = AutoModelForCausalLM.from_pretrained(
                    name, revision=revision, dtype=torch.float16).to("cuda").eval()
            size = 1 if kind == "verify" else batch_size
            for start in range(0, len(missing), size):
                batch = missing[start:start + size]
                try:
                    rows = generate_batch(model, tokenizer, questions, batch, kind, run)
                    for key, row in zip(batch, rows, strict=True):
                        validate(row, key, kind, run["config_id"])
                        save_json(checkpoints / f"{key}-{kind}.json", row)
                except (RuntimeError, ValueError, OSError) as exc:
                    with (root / "failures.jsonl").open("a") as log:
                        log.write(json.dumps([batch, kind, str(exc)]) + "\n")
                    raise
                if start // size % 5 == 0:
                    print(kind, start + len(batch), "of", len(missing), "pending calls")
            if count == 2:
                for key in keys:
                    row = json.loads((checkpoints / f"{key}-{kind}.json").read_text())
                    print(key, kind, row["parsed"], row["output_tokens"], row["truncated"])
        del model
        torch.cuda.empty_cache()
    if count == 2:
        save_json(root / "smoke.json", {"config_id": run["config_id"], "keys": keys,
                                        "outputs_checked": len(keys) * len(KINDS)})
    else:
        write_shards(root, keys, run)


def write_shards(root, keys, run):
    import pyarrow as pa
    import pyarrow.parquet as pq

    folder = root / "generations"
    folder.mkdir(exist_ok=True)
    size = run["config"]["shard_size"]
    for start in range(0, len(keys), size):
        rows = []
        for key in keys[start:start + size]:
            for kind in KINDS:
                row = json.loads((root / "checkpoints" / f"{key}-{kind}.json").read_text())
                validate(row, key, kind, run["config_id"])
                rows.append(row)
        out = folder / f"pilot-{start:03}.parquet"
        tmp = out.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist(rows), tmp)
        tmp.replace(out)
