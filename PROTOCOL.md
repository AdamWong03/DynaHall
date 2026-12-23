# Evaluation protocol

## Final predictions

Provide `id` (or `sample_id`) and `prediction`. The scorer accepts a single Yes or No, case-insensitive, with optional trailing period, exclamation mark or question mark. Other strings, including `invalid`, count as invalid. A missing output record is an error. For conversational models, use a documented parser to extract the answer before scoring. Historical outputs in the examples already contain each collector's parsed decision. The new parser avoids the historical substring match that could mistake “nobody” for No.

Accuracy counts invalid predictions as incorrect. FPR divides false affirmations by all gold negatives. FNR divides explicit false denials by all gold positives. Invalid predictions contribute to neither numerator. Affirmation is the share of all rows answered Yes. Precision is TP / predicted Yes, recall is TP / gold Yes and F1 is 2 TP / (predicted Yes + gold Yes). Undefined ratios are JSON null. Group reports use the reference labels. Supplied correctness flags are ignored.

## Recording a trajectory

Record the actual sequence of updates to one initially masked response, excluding the prompt. This format supports monotone unmasking. Each position must be written once. Do not interpolate, repeat a final decision, or simulate token-level updates for a parallel decoder.

Alongside the parsed final decision record `response_len`, optional zero-based `answer_position` (default 0), and a nonempty `steps` list. Each step needs these fields.

| Field | Meaning |
|---|---|
| `num_masked` | Remaining masked response positions before the update |
| `selected_positions` | Zero-based response positions written by this update |
| `p_yes_first_pos`, `p_no_first_pos` | Full-vocabulary probability masses for Yes and No variants at the chosen locus before the update |

The legacy field names stay fixed even for a nonzero answer position. Use the same locus at every step. For a retrospective conversational readout, identify the first generated binary answer token, then recover its earlier masses from the original trajectory. Report that policy separately. When the answer cannot be located reliably, score final answers only or report a separately identified control. Do not silently drop such cases.

The following fragment shows how to call `capture.py` inside your decoder. It assumes a single response and a tokenizer with an `encode` method. The model supplies the logits and write positions. Use the decoder's actual final output to determine `prediction`.

```python
from capture import token_groups, snapshot

groups = token_groups(lambda s: tokenizer.encode(s, add_special_tokens=False))
steps = []
# Inside each update, after selecting positions and before applying writes
probs = logits[0, prompt_length + answer_position].double().softmax(dim=-1)
steps.append(snapshot(probs, groups, num_masked, selected_response_positions))
```

The helper deduplicates single-token encodings of lowercase, title-case and uppercase variants with and without a leading space. It rejects empty or overlapping token sets. Never sum raw logits. Log the tokenizer, token IDs, prompt template, generation settings, response length and actual number of updates.

## Reading the report

- A positive Yes-minus-No mass gives Yes. Positive ties give No as in the source analyzer. Two zero masses are unresolved. Flips count reversals between successive resolved tendencies over the whole sequence.
- Progress equals 1 minus the current masked fraction. `commit_progress` averages progress just before the first write to the answer position. The readout on that update is still masked.
- At each target masked fraction, take the closest logged fraction at or above the target. Break ties using the first matching update. `readout_fpr` uses resolved negatives at that stage. `last_readout_fpr` uses the last pre-update snapshot. The top-level `fpr` uses decoded answers.
- At 0.8, `fp_yes_share` measures how many final false positives already favor Yes, divided by all final false positives. `strict_share_all_fp` adds the requirement that the locus is still masked, with the same denominator. `yes_given_masked_fp` divides by final false positives still masked at that stage. Unresolved readouts do not contribute to the Yes numerator.
- `emergence_wrong` averages the start of the last uninterrupted run of the terminal resolved tendency on final errors. It excludes trajectories with no resolved tendency or only one update. This legacy measure can differ from stabilization of the decoded text.
- `persistence` is the fraction of all records with an incorrect final output and no correct resolved tendency after the first wrong one. `correction` is final accuracy among ever-wrong records. `drift` is the final error rate among ever-correct records. Invalid finals count as errors here. An example may have both correct and incorrect intermediate tendencies.

The trajectory metrics are descriptive. Compare raw flip counts only with comparable sampling schedules.
