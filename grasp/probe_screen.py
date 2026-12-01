"""Early rejection certificates for GRASP's ordinary proposal and revision gates."""

from dataclasses import dataclass
from typing import Callable, Dict, List


class ProbePruned(Exception):
    """A partial probe with a proof that its candidate cannot win the gate."""

    def __init__(self, detail):
        self.detail = detail
        super().__init__(detail["reason"])


@dataclass(frozen=True)
class ProbeScreen:
    order: List[Dict]
    baseline_fixes: int
    baseline_regressions: int
    best_adjusted: int
    batch_size: int
    observe: Callable

    def __post_init__(self):
        if self.batch_size < 1:
            raise ValueError("Probe screen batch size must be positive")

    def check(self, evaluated, failing_ids, fixes, regressions, invalid_regressions,
              invalid_penalty):
        """Bound the native adjusted score using only the question groups still unseen."""
        if evaluated >= len(self.order):
            return
        skipped_ids = [sample["id"] for sample in self.order[evaluated:]]
        remaining_fails = sum(qid in failing_ids for qid in skipped_ids)
        upper = (fixes + remaining_fails - self.baseline_fixes
                 - (regressions - self.baseline_regressions)
                 - (invalid_penalty - 1) * invalid_regressions)
        if regressions > self.baseline_regressions:
            reason = "regression_budget"
        elif upper <= self.best_adjusted:
            # The native gate keeps the earlier candidate on a tie.
            reason = "score_bound"
        else:
            return
        raise ProbePruned({
            "reason": reason, "upper_bound": upper, "score_to_beat": self.best_adjusted,
            "baseline_fixes": self.baseline_fixes, "baseline_regressions": self.baseline_regressions,
            "observed": evaluated, "total": len(self.order),
            "partial_fixes": fixes, "partial_regressions": regressions,
            "partial_invalid_regressions": invalid_regressions,
            "evaluated_ids": [sample["id"] for sample in self.order[:evaluated]],
            "skipped_ids": skipped_ids,
        })
