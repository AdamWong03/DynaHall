"""DynaHall candidate split verifier, prompt exporter and offline scorer."""
import argparse
import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
HASHES = {
    "dev": "ed6c76c750916db1b9fbbd50a3689fde76fc7d628d1456d73d33c730bb6de023",
    "test": "34a653ef118811763f1e3f451fbbff0f06494d8d3cc8c508d970d825d3f1072d",
}
VALIDATION_HASH = "5b6c0c6c7294f11175dfbcf3d31fe39e1bf560c8d08776d2136e084e4e2b66b6"
SUFFIX = "Please answer yes or no. Answer the question using a single word or phrase."
STAGES = (0.8, 0.6, 0.4, 0.2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON field {key}")
        result[key] = value
    return result


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique_keys)
                require(isinstance(row, dict), "expected an object")
            except ValueError as exc:
                raise ValueError(f"{path}:{i}: {exc}") from exc
            yield row


def dataset(split):
    path = DATA / f"{split}.jsonl"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == HASHES[split],
            f"{split} checksum failed. Use the original LF files.")
    rows = list(records(path))
    return {r["id"]: r for r in rows}


def evidence_matches(row):
    e, p = row["evidence"], row["proposition"]
    task = row["task_type"]
    if task == "object_existence":
        require(p["object"] == e["queried_object"], row["id"])
        yes = p["object"] in e["present_objects"]
        require(e["queried_object_present"] == yes, row["id"])
    elif task == "count":
        require(p["queried_count"] == e["queried_count"], row["id"])
        delta = abs(p["queried_count"] - e["true_count"])
        require(delta <= 1, row["id"])
        yes = delta == 0
    elif task == "attribute":
        require(p["attribute_group"] == "color" and
                p["attribute"] == e["queried_attribute"], row["id"])
        yes = p["attribute"] in e["true_colors"]
        require(yes == e["queried_attribute_present"], row["id"])
    else:
        require(task == "relation" and p == e["queried_relation"], row["id"])
        yes = e["queried_relation_exists"]
        require(yes == e["relation_exists"], row["id"])
    return (row["answer"], row["label_type"]) == (
        ("yes", "positive") if yes else ("no", "negative")
    )


def verify():
    ids, images, pairs, totals = set(), Counter(), set(), Counter()
    stats = {}
    for split, n in (("dev", 1000), ("test", 7000)):
        rows = dataset(split)
        require(len(rows) == n and not ids.intersection(rows), f"{split} IDs")
        ids.update(rows)
        current = Counter()
        for sid, row in rows.items():
            image = row["image"]
            key = (image["source"], image["file_name"])
            require(key not in images, f"overlapping image {key}")
            current[key] += 1
            pair = (key, row["question"])
            require(pair not in pairs, f"duplicate question {sid}")
            pairs.add(pair)
            require(evidence_matches(row), f"label/evidence mismatch {sid}")
            totals[row["task_type"], row["answer"]] += 1
        images.update(current)
        stats[split] = dict(rows=n, images=len(current), sha256=HASHES[split],
                            labels=dict(Counter(r["answer"] for r in rows.values())))
    require(len(images) == 6395 and max(images.values()) <= 2, "image counts")
    require(len(totals) == 8 and set(totals.values()) == {1000}, "balance")

    validation_path = DATA / "human_validation_results_v1_0.jsonl"
    require(hashlib.sha256(validation_path.read_bytes()).hexdigest() == VALIDATION_HASH,
            "human validation checksum failed")
    validation = list(records(validation_path))
    v_ids = [r["sample_id"] for r in validation]
    require(len(v_ids) == len(set(v_ids)) == 820 and set(v_ids) <= ids, "validation IDs")
    required = ("sample_id", "valid", "label_correct", "question_natural",
                "visually_clear", "ambiguous")
    for row in validation:
        require(isinstance(row["sample_id"], str) and all(k in row for k in required),
                f"invalid validation row {row.get('sample_id')}")
        require(all(type(row[k]) is bool for k in required[1:]),
                f"non-boolean validation fields {row['sample_id']}")
    stats["human_validation"] = dict(
        rows=len(validation),
        valid=sum(r["valid"] for r in validation),
        label_correct=sum(r["label_correct"] for r in validation),
    )
    return stats


def prepare(rows, coco, gqa, output):
    roots = {"COCO": coco, "GQA": gqa}
    prompts = []
    for sid, row in rows.items():
        im = row["image"]
        path = roots[im["source"]] / im["file_name"]
        require(path.is_file() and path.stat().st_size, f"missing or empty image {path}")
        prompts.append({"id": sid, "image_path": str(path.resolve()),
                        "prompt": row["question"].strip() + " " + SUFFIX})
    with output.open("x", encoding="utf-8") as out:
        for prompt in prompts:
            print(json.dumps(prompt, ensure_ascii=False), file=out)
    return {"prompts": len(prompts)}


def parse(text):
    require(isinstance(text, str), "prediction must be text or the string invalid")
    match = re.fullmatch(r"(yes|no)[.!?]?", text.strip(), re.IGNORECASE)
    return match.group(1).lower() if match else "invalid"


def tendency(step):
    y, n = step["p_yes_first_pos"], step["p_no_first_pos"]
    require(all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1
                for v in (y, n)) and y + n <= 1.00001, "invalid Yes/No masses")
    if y == n == 0:
        return None
    return "yes" if y > n else "no"


def trajectory(row, gold, correct):
    length, steps = row["response_len"], row["steps"]
    locus = row.get("answer_position", 0)
    require(type(length) is int and length > 0 and type(locus) is int
            and 0 <= locus < length, "invalid response length or answer position")
    require(isinstance(steps, list) and steps, "empty trajectory")
    require(row.get("total_steps", len(steps)) == len(steps), "step count mismatch")
    selected, ratios, prefs = set(), [], []
    commit = None
    for i, step in enumerate(steps):
        require(isinstance(step, dict) and step.get("step", i) == i, "step order")
        masked, writes = step["num_masked"], step["selected_positions"]
        require(type(masked) is int and masked == length - len(selected)
                and masked > 0, f"incorrect pre-update mask count at {i}")
        require(isinstance(writes, list), "selected_positions must be a list")
        for pos in writes:
            require(type(pos) is int and 0 <= pos < length and pos not in selected,
                    f"invalid or repeated write at step {i}")
            selected.add(pos)
            if pos == locus:
                commit = i
        ratios.append(masked / length)
        prefs.append(tendency(step))
    require(len(selected) == length and commit is not None, "incomplete trajectory")
    resolved = [(i, p) for i, p in enumerate(prefs) if p is not None]
    changes = [i for (_, old), (i, new) in zip(resolved, resolved[1:]) if old != new]
    emergence = None
    if resolved and len(steps) > 1:
        emergence = 1 - ratios[changes[-1] if changes else resolved[0][0]]
    wrong = [p != gold for _, p in resolved]
    stages = {}
    for target in STAGES:
        # The first minimum breaks ties in favor of the earliest logged state.
        i = min((j for j, r in enumerate(ratios) if r >= target - 1e-9),
                key=ratios.__getitem__)
        stages[str(target)] = (prefs[i], i <= commit)
    return dict(steps=len(steps), stages=stages, flips=len(changes),
                ever_wrong=any(wrong), ever_correct=not all(wrong),
                persistent=not correct and any(wrong) and all(wrong[wrong.index(True):]),
                emergence=emergence, commit_progress=1 - ratios[commit],
                last_readout=prefs[-1])


def rate(n, d):
    return n / d if d else None


def mean(values):
    data = [v for v in values if v is not None]
    return rate(sum(data), len(data))


def summarize(rows, mode):
    n = len(rows)
    neg = [r for r in rows if r["gold"] == "no"]
    pos = n - len(neg)
    fp = [r for r in neg if r["pred"] == "yes"]
    fn = sum(r["gold"] == "yes" and r["pred"] == "no" for r in rows)
    yes = sum(r["pred"] == "yes" for r in rows)
    tp = yes - len(fp)
    out = dict(n=n, positives=pos, negatives=len(neg), fp=len(fp), fn=fn,
               accuracy=mean(r["correct"] for r in rows),
               fpr=rate(len(fp), len(neg)), fnr=rate(fn, pos),
               affirmation=rate(yes, n), invalid=mean(r["pred"] == "invalid" for r in rows),
               precision=rate(tp, yes), recall=rate(tp, pos), f1=rate(2*tp, yes+pos))
    if mode == "final":
        return out
    stages = {}
    for target in STAGES:
        key = str(target)
        resolved_neg = [r["stages"][key][0] for r in neg if r["stages"][key][0] is not None]
        eligible = [r for r in fp if r["stages"][key][1]]
        strict = sum(r["stages"][key][0] == "yes" for r in eligible)
        global_yes = sum(r["stages"][key][0] == "yes" for r in fp)
        stages[key] = dict(resolved_negatives=len(resolved_neg),
                           readout_fpr=rate(resolved_neg.count("yes"), len(resolved_neg)),
                           fp_yes=global_yes, fp_yes_share=rate(global_yes, len(fp)),
                           fp_still_masked=len(eligible), fp_masked_yes=strict,
                           strict_share_all_fp=rate(strict, len(fp)),
                           yes_given_masked_fp=rate(strict, len(eligible)))
    wrong = [r for r in rows if not r["correct"]]
    out.update(stages=stages, flips=mean(r["flips"] for r in rows),
               emergence_wrong=mean(r["emergence"] for r in wrong),
               emergence_wrong_n=sum(r["emergence"] is not None for r in wrong),
               persistence=mean(r["persistent"] for r in rows),
               correction=mean(r["correct"] for r in rows if r["ever_wrong"]),
               drift=mean(not r["correct"] for r in rows if r["ever_correct"]),
               commit_progress=mean(r["commit_progress"] for r in rows),
               updates=dict(sorted(Counter(r["steps"] for r in rows).items())),
               last_readout_fpr=mean(r["last_readout"] == "yes" for r in neg
                                     if r["last_readout"] is not None))
    return out


def score(data, predictions, mode):
    seen, rows = set(), []
    groups = {key: defaultdict(list) for key in ("task_type", "negative_type", "source")}
    for pred in predictions:
        sid = pred.get("id", pred.get("sample_id"))
        require(isinstance(sid, str) and sid in data, f"unknown id {sid}")
        require(sid == pred.get("sample_id", sid) and sid not in seen, f"conflicting/duplicate id {sid}")
        seen.add(sid)
        ref = data[sid]
        gold = ref["answer"]
        require("error" not in pred, f"collection error on {sid}")
        require(pred.get("answer", gold) == gold, f"conflicting label for {sid}")
        try:
            answer = parse(pred["prediction"])
            row = dict(gold=gold, pred=answer, correct=answer == gold)
            if mode == "trajectory":
                row.update(trajectory(pred, gold, row["correct"]))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{sid}: {exc}") from exc
        rows.append(row)
        groups["task_type"][ref["task_type"]].append(row)
        groups["source"][ref["image"]["source"]].append(row)
        if ref["negative_type"]:
            groups["negative_type"][ref["negative_type"]].append(row)
    require(len(rows) == len(data), f"missing {len(data)-len(rows)} predictions")
    return {"mode": mode, "overall": summarize(rows, mode),
            **{"by_" + k: {name: summarize(rs, mode) for name, rs in sorted(g.items())}
               for k, g in groups.items()}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="cmd", required=True)
    commands.add_parser("verify")
    for cmd in ("prepare", "final", "trajectory"):
        sub = commands.add_parser(cmd)
        sub.add_argument("--split", required=True, choices=HASHES)
        if cmd == "prepare":
            for key in ("coco", "gqa", "output"):
                sub.add_argument("--" + key, type=Path, required=True)
        else:
            sub.add_argument("predictions", type=Path)
    args = cli.parse_args()
    try:
        if args.cmd == "verify":
            report = verify()
        elif args.cmd == "prepare":
            report = prepare(dataset(args.split), args.coco, args.gqa, args.output)
        else:
            report = score(dataset(args.split), records(args.predictions), args.cmd)
            report.update(split=args.split, dataset_sha256=HASHES[args.split])
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError, TypeError, EOFError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
