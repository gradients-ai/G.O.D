"""The GRPO evaluation's loop rule on token ids. Standard library and pydantic only: no torch or vLLM.

A sample is stopped, and scores 0, as soon as the same ngram_tokens-token sequence has appeared `repeats` times in its
output; occurrences may overlap. The rule reads the generated token ids only, in order, so where it fires is a pure
function of the sample's tokens: the same tokens stop at the same place on any GPU and in any batch.
"""

from core.models.grpo_eval_models import GrpoLoopRule


class LoopDetector:
    """The rule applied incrementally, one sample's tokens fed as they are generated.

    Memory is one dict entry per distinct n-gram seen, so a sample costs at most its own length in entries.
    """

    def __init__(self, rule: GrpoLoopRule):
        self.rule = rule
        self.tokens: list[int] = []
        self.counts: dict[tuple[int, ...], int] = {}

    def feed(self, token_ids: list[int]) -> int | None:
        """Append token_ids; the output length at which the rule fires (its first firing), else None.

        Once it has fired the sample is stopped, so a detector is not fed again after that.
        """
        n, repeats = self.rule.ngram_tokens, self.rule.repeats
        for token in token_ids:
            self.tokens.append(token)
            if len(self.tokens) < n:
                continue
            key = tuple(self.tokens[-n:])
            count = self.counts.get(key, 0) + 1
            self.counts[key] = count
            if count >= repeats:
                return len(self.tokens)
        return None


def loop_stop_length(token_ids: list[int], rule: GrpoLoopRule) -> int | None:
    """How many of token_ids a sample keeps before the rule stops it, or None when it never fires."""
    return LoopDetector(rule).feed(token_ids)
