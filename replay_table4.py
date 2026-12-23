"""Re-score archived attribute-subtype predictions for the Table 4 diagnostic."""
import csv
import hashlib
import json

from dynahall import DATA, records, require

SUBTYPE_SHA256 = "50c7fd9c77a7c509c0e6051f07194824b29b53459395f2fbb1f14e9ecdb58e1f"
EXAMPLES = DATA.parent / "examples"


def read_predictions(filename):
    with (EXAMPLES / filename).open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require(rows and list(rows[0]) == ["id", "mmada_base", "dimple"], f"{filename}: bad header")
    ids = [r["id"] for r in rows]
    require(len(ids) == len(set(ids)), f"{filename}: duplicate or empty ids")
    for row in rows:
        require(row["mmada_base"] in ("yes", "no") and row["dimple"] in ("yes", "no"),
                f"{filename}: invalid prediction for {row['id']}")
    return rows


def summarize(refs, predictions):
    require([r["id"] for r in predictions] == [r["id"] for r in refs], "id order mismatch")
    neg = [r for r in refs if r["answer"] == "no"]
    pos = [r for r in refs if r["answer"] == "yes"]
    out = {}
    for model in ("mmada_base", "dimple"):
        pred = dict(zip((r["id"] for r in refs), (p[model] for p in predictions), strict=True))
        fp = sum(pred[r["id"]] == "yes" for r in neg)
        fn = sum(pred[r["id"]] == "no" for r in pos)
        correct = sum(pred[r["id"]] == r["answer"] for r in refs)
        out[model] = dict(n=len(refs), correct=correct, accuracy=correct / len(refs),
                          fp=fp, fp_rate=fp / len(neg), fn=fn, fn_rate=fn / len(pos))
    return out


def replay():
    path = DATA / "dynahall_attr_multi_v1.jsonl"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == SUBTYPE_SHA256,
            "attribute subtype checksum failed")
    subtype = list(records(path))
    require(len(subtype) == len({r["id"] for r in subtype}) == 800, "attribute subtype ids")
    groups = {}
    for r in subtype:
        prop, ev = r["proposition"], r["evidence"]
        group = prop["attribute_group"]
        require(r["task_type"] == "attribute" and group in ("material", "shape"), r["id"])
        yes = prop["attribute"] in ev["true_values"]
        require(ev["queried_attribute"] == prop["attribute"]
                and ev["queried_attribute_present"] == yes, r["id"])
        require(r["answer"] == ("yes" if yes else "no"), f"{r['id']}: label mismatch")
        groups[group] = groups.get(group, 0) + 1
    require(groups == {"material": 400, "shape": 400}, "attribute subtype balance")

    subtype_pred = read_predictions("attr_subtype_predictions.csv")
    report = {}
    for group in ("material", "shape"):
        refs = [r for r in subtype if r["proposition"]["attribute_group"] == group]
        preds = [p for r, p in zip(subtype, subtype_pred) if r["proposition"]["attribute_group"] == group]
        report[group] = summarize(refs, preds)

    test_attr = [r for r in records(DATA / "test.jsonl") if r["task_type"] == "attribute"]
    require(len(test_attr) == 1749
            and all(r["proposition"]["attribute_group"] == "color" for r in test_attr),
            "test attributes")
    color = test_attr[:600]
    color_pred = read_predictions("color600_predictions.csv")
    report["color"] = summarize(color, color_pred)
    return {group: report[group] for group in ("color", "material", "shape")}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
