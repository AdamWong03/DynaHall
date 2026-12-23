# DynaHall

**Benchmark release · frozen v1.0 splits**  
[Before the Token Commits: Trajectory-Level Benchmarking of Visual Hallucinations in Diffusion VLMs](https://arxiv.org/abs/2609.34772)

DynaHall asks yes/no questions about images. You can evaluate final answers alone or track how a diffusion model's answer preference evolves before and after it writes the answer token.

This benchmark release includes the 8,000 archived questions and labels, a CPU scorer, two sets of recorded trajectories, the complete 820-row human-validation record, and the archived attribute-subtype diagnostic for Table 4. It does not include images, model weights, model-specific inference code, or method/steering code. See [scope and discrepancies](NOTES.md) before citing results. The 2,000 attribute questions in the main benchmark cover **color only**; the separate subtype inputs are documented below.

## Reproduce a score in a minute

Use Python 3.10+ from this directory. Scoring uses the standard library. These commands replay saved outputs without downloading images or loading a model.

```bash
python dynahall.py verify
python -m unittest -v
python dynahall.py trajectory --split test examples/dimple7b_test7000.jsonl.gz
python dynahall.py final --split dev examples/mmada_base_dev1000.jsonl.gz
python replay_table4.py
```

| Archived run | Split | Correct | FP / negatives | FN / positives |
|---|---|---:|---:|---:|
| MMaDA-Base | dev | 674 / 1,000 | 205 / 483 | 121 / 517 |
| Dimple-7B | test | 5,695 / 7,000 | 697 / 3,517 | 608 / 3,483 |

These rows are on different splits. Use the same split and inference settings for model comparisons.

## Attribute-subtype diagnostic (Table 4)

`python replay_table4.py` scores archived final predictions on two separate inputs:

- `data/dynahall_attr_multi_v1.jsonl`: 800 controlled attribute questions, balanced 400 material and 400 shape (200 Yes and 200 No per subtype).
- The first 600 attribute rows of `test.jsonl` in file order: 307 Yes and 293 No, all color.

| Model | Subtype | n | Accuracy | FP / negatives | FN / positives |
|---|---|---:|---:|---:|---:|
| MMaDA-Base | color (600-row subset) | 600 | 72.2% | 20.1% | 35.2% |
| MMaDA-Base | material | 400 | 65.0% | 9.0% | 61.0% |
| MMaDA-Base | shape | 400 | 60.3% | 30.5% | 49.0% |
| Dimple-7B | color (600-row subset) | 600 | 85.8% | 7.8% | 20.2% |
| Dimple-7B | material | 400 | 86.5% | 2.0% | 25.0% |
| Dimple-7B | shape | 400 | 77.5% | 14.5% | 30.5% |

The 600-row color column is not the full 1,749-row test attribute set (on all 1,749, Dimple is 85.1% / 7.2% / 22.8% and MMaDA-Base is 74.8% / 17.4% / 33.0%). Do not pool the 800-row subtype control into the main 8,000-row benchmark. Rates use conventional half-up rounding; for example, 241/400 = 60.25% prints as 60.3%.

## Human validation

`data/human_validation_results_v1_0.jsonl` contains all 820 merged judgments for a stratified sample drawn from the 8,000 main rows: 798 valid (97.3%) and 803 labels marked correct (97.9%). The archive has no annotator identifiers or per-annotator records, so inter-annotator agreement cannot be recomputed. The frozen rows are unchanged; see [NOTES.md](NOTES.md) before revising labels.

## Evaluate your own model

1. Obtain [COCO 2017 validation images](https://cocodataset.org/#download) and [GQA images](https://cs.stanford.edu/people/dorarad/gqa/download.html) from their providers. Pass the folders directly containing the JPEGs. Preserve original filenames, including leading zeros.
2. Export prompts, starting on dev. The exporter checks that all referenced image files exist and are nonempty. It refuses to overwrite an existing file.

```bash
python dynahall.py prepare --split dev --coco /path/to/val2017 --gqa /path/to/images --output prompts-dev.jsonl
```

3. Run your model on each image and its `prompt`. Keep `id` only for joining results. Never feed benchmark rows to the model. They contain labels, evidence and construction metadata. Use dev for model selection. Run the frozen configuration on test by substituting `test` and new filenames.
4. Save one JSON object per line, in any order. This example illustrates the format of a single record.

```json
{"id":"dynahall_v1_count_000106","prediction":"Yes"}
```

```bash
python dynahall.py final --split dev predictions-dev.jsonl > metrics-dev.json
```

For trajectory analysis, include the per-update masses and writes described in [PROTOCOL.md](PROTOCOL.md). Inspect the first real example with the following command.

```bash
python -c "import gzip; print(next(gzip.open('examples/dimple7b_test7000.jsonl.gz','rt')))"
python dynahall.py trajectory --split dev trajectories-dev.jsonl > trajectory-dev.json
```

The scorer returns fractions, counts, normalized progress and task, source and negative-subtype breakdowns. It rejects missing, extra or repeated IDs. Report invalid rate with accuracy, FPR and FNR. Report the number of actual updates and answer position policy alongside trajectory results.

## Data and attribution

| Split | Questions | Images | Yes | No |
|---|---:|---:|---:|---:|
| dev | 1,000 | 801 | 517 | 483 |
| test | 7,000 | 5,594 | 3,483 | 3,517 |

Across the two splits, each of object existence, counting, color and relations contributes 1,000 positive and 1,000 negative questions. Image keys are disjoint across splits by source and filename. The separate `dynahall_attr_multi_v1.jsonl` control adds material and shape questions and is not part of the 8,000-row split. The data rely on COCO instance annotations and GQA validation scene graphs. Please acknowledge both datasets and follow the source providers' terms. No license for third-party images is granted here.

```bibtex
@article{wang2026before,
  title={Before the Token Commits: Trajectory-Level Benchmarking of Visual Hallucinations in Diffusion VLMs},
  author={Wang, Yadong and Yue, Siping and Tian, Yu and Geng, Chuanxing and Chen, Xiang},
  journal={arXiv preprint arXiv:2609.34772},
  year={2026}
}
```

## License

- Evaluation code (`*.py`) is released under the MIT License; see [LICENSE](LICENSE).
- DynaHall benchmark questions, labels, splits, human-validation records, and the attribute-subtype control data created by the authors are released under CC BY 4.0; see [LICENSE-DATA](LICENSE-DATA).
- Images and upstream annotations from COCO and GQA are not included and remain subject to their respective licenses and terms. The licenses above do not override those terms.
