# Reproduction notes

The dev and test JSONL files preserve the original candidate bytes. The filenames are shortened. The human-validation and separate subtype files preserve their original bytes. `SHA256SUMS` covers data and replay inputs. The evaluator verifies the main split hashes before scoring, and `verify` also checks the human-validation hash. Structural checks compare labels to the stored evidence. They do not independently reannotate images or establish that every source annotation is complete.

## Scope of the evidence

- The 2,000 attribute questions in the main 8,000-row benchmark all use color. The 1,749 test attributes yield Dimple accuracy 85.1%, FPR 7.2% and FNR 22.8%. Table 4 of arXiv v1 is reproduced from separate inputs: the 800-row `dynahall_attr_multi_v1.jsonl` control (400 material, 400 shape) and the first 600 attribute rows of `test.jsonl` (color). `replay_table4.py` gives MMaDA-Base 72.2/20.1/35.2 (color), 65.0/9.0/61.0 (material), 60.3/30.5/49.0 (shape), and Dimple-7B 85.8/7.8/20.2 (color), 86.5/2.0/25.0 (material), 77.5/14.5/30.5 (shape) for accuracy/FP/FN, matching the paper at reported precision (241/400 = 60.25%). Do not pool the separate controls into the main test split.
- `human_validation_results_v1_0.jsonl` contains all 820 merged judgments: 798 valid (97.3%) and 22 invalid; 803 labels marked correct (97.9%) and 17 incorrect. The file has no annotator identifiers or per-annotator breakdown, so annotator counts and inter-annotator agreement cannot be independently recomputed from this archive. The original `human_verified` build field is not an audit outcome.
- The previously flagged items `dynahall_v1_attr_001935` and `dynahall_v1_count_000123` (label issues) and `dynahall_v1_attr_001301`, `dynahall_v1_attr_000745` and `dynahall_v1_count_000822` (ambiguity) remain in the frozen test set, as do all other invalid or incorrect judgments, so denominators stay reproducible. Treat any later corrections as a separate version with a change table.
- The replay files retain the original IDs, final predictions, response lengths, probability masses and write positions. They omit local paths, generated text and gold metadata. These are recorded outputs. Replaying them does not rerun the models.

## Dimple-7B on 7,000 test questions

There are 64 response positions and 8–14 actual updates. The MMaDA-Base dev replay has 64 positions and 64 updates. For Dimple, the overall final scores and the four task accuracies reproduce to the reported precision. The 80%-masked checkpoint needs special care.

| Quantity | Numerator / denominator | Rate |
|---|---:|---:|
| Final FPs already favoring Yes, regardless of commitment | 645 / 697 | 92.5% |
| Final FPs with the answer still masked | 680 / 697 | 97.6% |
| Final FPs both masked and favoring Yes | 628 / 697 | 90.1% |
| Yes among still-masked final FPs | 628 / 680 | 92.4% |

With the archived stage selector we cannot reproduce the 91.8% Early-FP entry in Table 3 of arXiv v1. The difference remains unresolved. The stricter masked-locus value answers a different question.

