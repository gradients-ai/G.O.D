"""The eval-set fingerprint. Standard library only, so the evaluator images without torch can import it."""

import hashlib
from collections.abc import Iterable


def eval_set_fingerprint(parts: Iterable[bytes]) -> str:
    """Stable identifier for the exact held-out examples, in the exact order they were scored.

    The paired boss-round comparison matches example i of one model against example i of another,
    which is only meaningful if both were scored on the same set in the same order. That is NOT
    guaranteed: the eval set is filtered by a sequence_len derived from the candidate model's
    max_position_embeddings, so models with different context windows keep different examples.
    Equal vector lengths do not catch it - two different 900-example sets are both 900 long - so
    the comparison refuses to pair unless these match.
    """
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part)
        digest.update(b"\x00")
    return digest.hexdigest()[:32]
