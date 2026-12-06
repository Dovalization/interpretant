"""Seeds derived from a step's seed, so each draw has its own reproducible random stream."""

from __future__ import annotations

import hashlib


def build_seed(seed: int, *labels: object) -> int:
    """A 64-bit seed hashed (sha256) from the step's seed and the labels naming one draw."""
    text = ":".join(str(part) for part in (seed, *labels))
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)
