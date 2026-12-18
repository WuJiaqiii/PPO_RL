"""Time-domain diagnostics for 50 Hz filming episodes. No torch required."""

import numpy as np


def sweep(error, centered, dead, warmup=250):
    """Arrays are time x episodes. All denominators include failed episodes."""
    if (
        error.shape != centered.shape
        or error.shape != dead.shape
        or error.ndim != 2
        or len(error) <= warmup
    ):
        raise ValueError("Expected equal time x batch arrays after warmup")
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite distance")
    live = ~np.maximum.accumulate(dead.astype(bool), axis=0)
    valid = (live & centered.astype(bool))[warmup:]
    for cm in (20, 25, 30, 35, 40):
        ok = valid & (error[warmup:] < cm / 100)
        count = ok.sum(0)
        # Longest continuous unqualified interval, including time after an exit.
        index = np.arange(1, len(ok) + 1)[:, None]
        longest = (index - np.maximum.accumulate(index * ok, axis=0)).max(0) / 50
        for pct in (80, 85, 90, 95, 100):
            yield dict(
                cm=cm,
                pct=pct,
                n=len(count),
                score=float(ok.mean()),
                success=float(((100 * count >= pct * len(ok)) & live[-1]).mean()),
                longest_bad_s=float(longest.mean()),
            )


def interaction(scores):
    """Difference of differences in percentage points, with all other factors on."""
    return 100 * ((scores[11] - scores[9]) - (scores[18] - scores[19]))
