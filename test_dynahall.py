import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import dynahall as dh


def sample(i, label):
    return dict(id=i, answer=label, image={"source": "COCO", "file_name": i + ".jpg"},
                task_type="count", negative_type="count_off_by_one" if label == "no" else None,
                question="Are there exactly two cats?")


DATA = {"a": sample("a", "yes"), "b": sample("b", "no")}


def trace(sid, final, signs, writes):
    steps = []
    for i, (sign, pos) in enumerate(zip(signs, writes, strict=True)):
        steps.append(dict(num_masked=len(signs)-i, selected_positions=[pos],
                          p_yes_first_pos=float(sign == "Y"),
                          p_no_first_pos=float(sign == "N")))
    return dict(id=sid, prediction=final, steps=steps, response_len=len(signs))


class Metrics(unittest.TestCase):
    def test_output_denominators(self):
        rows = [dict(id="a", prediction="invalid"), dict(sample_id="b", prediction="Yes.")]
        out = dh.score(DATA, rows, "final")
        self.assertEqual(out["overall"]["fnr"], 0)
        self.assertEqual(out["overall"]["accuracy"], 0)
        self.assertEqual(out["overall"]["invalid"], 0.5)
        self.assertEqual(out["overall"]["fpr"], 1)
        self.assertIsNone(out["by_negative_type"]["count_off_by_one"]["fnr"])

    def test_bad_inputs(self):
        a = dict(id="a", prediction="Yes")
        b = dict(id="b", prediction="No")
        for rows in ([a], [a, b, a], [a, b, dict(id="c")], [a, dict(b, error="OOM")],
                     [a, dict(b, answer="yes")], [a, dict(b, sample_id="a")], [a, dict(id="b")]):
            with self.assertRaises(ValueError):
                dh.score(DATA, rows, "final")

    def test_strict_final(self):
        for text in ["yesterday", "nobody", "yes and no", "I think yes", ""]:
            self.assertEqual(dh.parse(text), "invalid")
        self.assertEqual(dh.parse(" NO. "), "no")

    def test_commit_boundary(self):
        for writes, expected in [([1,0,2,3,4], 1), ([0,1,2,3,4], 0)]:
            t = trace("b", "yes", "NYYYY", writes)
            out = dh.score({"b": DATA["b"]}, [t], "trajectory")["overall"]
            stage = out["stages"]["0.8"]
            self.assertEqual(stage["fp_yes_share"], 1)
            self.assertEqual(stage["strict_share_all_fp"], expected)
            self.assertAlmostEqual(out["emergence_wrong"], 0.2)
            self.assertEqual(out["persistence"], 1)
            self.assertEqual(out["drift"], 1)

    def test_unresolved_and_reversals(self):
        t = trace("a", "yes", "N?YN", [0,1,2,3])
        out = dh.score({"a": DATA["a"]}, [t], "trajectory")["overall"]
        self.assertEqual(out["flips"], 2)
        self.assertEqual(out["correction"], 1)
        self.assertIsNone(out["emergence_wrong"])
        self.assertIsNone(out["last_readout_fpr"])
        self.assertIsNone(out["stages"]["0.8"]["fp_yes_share"])

    def test_final_distinct_from_tendency(self):
        t = trace("b", "no", "YY", [1,0])
        out = dh.score({"b": DATA["b"]}, [t], "trajectory")["overall"]
        self.assertEqual(out["fpr"], 0)
        self.assertEqual(out["last_readout_fpr"], 1)

    def test_anchor(self):
        t = trace("b", "yes", "YYYYY", [0,1,2,3,4])
        t["answer_position"] = 4
        out = dh.score({"b": DATA["b"]}, [t], "trajectory")["overall"]
        self.assertEqual(out["commit_progress"], 0.8)
        self.assertEqual(out["stages"]["0.8"]["strict_share_all_fp"], 1)

    def test_invalid_trajectory(self):
        for field, value in [("num_masked", 1), ("selected_positions", [1]),
                             ("selected_positions", [-1]), ("p_yes_first_pos", -1),
                             ("p_no_first_pos", 0.9), ("p_yes_first_pos", float("nan"))]:
            t = trace("b", "no", "YN", [0,1])
            t["steps"][0][field] = value
            with self.assertRaises(ValueError):
                dh.score({"b": DATA["b"]}, [t], "trajectory")
        t = trace("b", "no", "YN", [0,1])
        t["steps"].pop()
        with self.assertRaises(ValueError):
            dh.score({"b": DATA["b"]}, [t], "trajectory")

    def test_no_answer_in_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "questions.jsonl"
            with self.assertRaises(ValueError):
                dh.prepare(DATA, root, root, dest)
            self.assertFalse(dest.exists())
            for key in DATA:
                (root / (key + ".jpg")).write_bytes(b"fixture")
            dh.prepare(DATA, root, root, dest)
            rows = list(dh.records(dest))
            self.assertEqual(len(rows), 2)
            self.assertEqual(set(rows[0]), {"id","image_path","prompt"})
            self.assertEqual(rows[0]["prompt"], DATA["a"]["question"] + " " + dh.SUFFIX)
            with self.assertRaises(FileExistsError):
                dh.prepare(DATA, root, root, dest)

    def test_checksums_and_splits(self):
        report = dh.verify()
        self.assertEqual(report["test"]["images"], 5594)
        self.assertEqual(report["human_validation"],
                         {"rows": 820, "valid": 798, "label_correct": 803})

    def test_capture(self):
        from capture import token_groups, snapshot
        groups = token_groups(lambda word: [0, 1] if word.startswith(" ") else
                              [int(word.lower() == "no")])
        self.assertEqual(groups, ([0], [1]))
        step = snapshot([0.25, 0.1, 0.65], groups, 1, [0])
        self.assertEqual(step["p_yes_first_pos"], 0.25)
        self.assertEqual(dh.tendency(step), "yes")
        with self.assertRaises(ValueError):
            token_groups(lambda word: [0])

    def test_real_archives(self):
        cases = [
            ("dev", "mmada_base_dev1000", 674, 205, 121, 199, 199,
             "b29be96d3b1450afe52f63c19c539e6d03103eff0cc4314a948207f05ae18f86"),
            ("test", "dimple7b_test7000", 5695, 697, 608, 645, 628,
             "3226447da2c5676c49d4657e4bd90662640ed55265cb6043934b9221332eb9bf"),
        ]
        for split, name, correct, fp, fn, early, strict, checksum in cases:
            path = dh.DATA.parent / "examples" / (name + ".jsonl.gz")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), checksum)
            data = dh.dataset(split)
            out = dh.score(data, dh.records(path), "trajectory")["overall"]
            self.assertEqual(out["accuracy"], correct / len(data))
            self.assertEqual((out["fp"], out["fn"]), (fp, fn))
            stage = out["stages"]["0.8"]
            self.assertEqual((stage["fp_yes"], stage["fp_masked_yes"]), (early, strict))
            with gzip.open(path, "rt", encoding="utf-8") as rows:
                for line in rows:
                    row = json.loads(line)
                    self.assertEqual(set(row), {"id","prediction","response_len","steps"})
                    for step in row["steps"]:
                        self.assertEqual(set(step), {"num_masked","selected_positions",
                                                     "p_yes_first_pos","p_no_first_pos"})

    def test_table4_replay(self):
        from replay_table4 import replay
        report = replay()
        expected = {
            ("mmada_base", "color"): (600, 433, 59, 108),
            ("mmada_base", "material"): (400, 260, 18, 122),
            ("mmada_base", "shape"): (400, 241, 61, 98),
            ("dimple", "color"): (600, 515, 23, 62),
            ("dimple", "material"): (400, 346, 4, 50),
            ("dimple", "shape"): (400, 310, 29, 61),
        }
        for (model, group), values in expected.items():
            row = report[group][model]
            self.assertEqual((row["n"], row["correct"], row["fp"], row["fn"]), values)


if __name__ == "__main__":
    unittest.main()
