"""Small optional adapter for monotone masked decoding. No framework dependency."""
import math

from dynahall import require


def token_groups(encode):
    """encode(text) should return a sequence of token IDs without special tokens."""
    def variants(word):
        ids = set()
        for form in (word, word.title(), word.upper()):
            for prefix in ("", " "):
                pieces = encode(prefix + form)
                if len(pieces) == 1:
                    ids.add(int(pieces[0]))
        return sorted(ids)

    yes, no = variants("yes"), variants("no")
    require(yes and no and set(yes).isdisjoint(no), "empty or overlapping Yes/No IDs")
    return yes, no


def snapshot(probs, groups, num_masked, positions):
    """Take a full-vocabulary probability vector at the answer locus before writing."""
    yes, no = groups
    require(yes and no and len(set(yes + no)) == len(yes) + len(no)
            and all(0 <= i < len(probs) for i in yes + no), "invalid token groups")
    return {
        "num_masked": int(num_masked),
        "selected_positions": [int(x) for x in positions],
        "p_yes_first_pos": math.fsum(float(probs[i]) for i in yes),
        "p_no_first_pos": math.fsum(float(probs[i]) for i in no),
    }
