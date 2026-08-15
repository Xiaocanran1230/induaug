"""Negative-transfer fuse and deterministic rollback actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Tuple


@dataclass(frozen=True)
class FuseDecision:
    triggered: bool
    delta_points: float
    consecutive_bad_rounds: int
    reason_codes: Tuple[str, ...]
    next_synthetic_ratio_multiplier: float
    rollback_to_real_only: bool


class NegativeTransferFuse:
    def __init__(
        self,
        drop_threshold_points: float = 1.0,
        consecutive_rounds: int = 2,
        critical_class_drop_points: float = 1.0,
    ):
        self.drop_threshold_points = drop_threshold_points
        self.consecutive_rounds = consecutive_rounds
        self.critical_class_drop_points = critical_class_drop_points
        self.bad_rounds = 0

    def reset(self) -> None:
        self.bad_rounds = 0

    def update(
        self,
        real_only_metric: float,
        augmented_metric: float,
        per_class_delta_points: Mapping[str, float] = None,
    ) -> FuseDecision:
        """Update with metrics expressed in percentage points, e.g. 91.2."""

        delta = float(augmented_metric) - float(real_only_metric)
        reasons = []
        if delta < -self.drop_threshold_points:
            self.bad_rounds += 1
            reasons.append("GLOBAL_METRIC_DROP")
        else:
            self.bad_rounds = 0
        critical_drop = False
        for class_name, class_delta in dict(per_class_delta_points or {}).items():
            if float(class_delta) < -self.critical_class_drop_points:
                critical_drop = True
                reasons.append("CRITICAL_CLASS_DROP:%s" % class_name)
        triggered = critical_drop or self.bad_rounds >= self.consecutive_rounds
        if triggered:
            reasons.extend(
                ("LOWER_SYNTHETIC_RATIO", "DISABLE_TRIGGERING_TEMPLATE", "ROLLBACK_REAL_ONLY")
            )
        return FuseDecision(
            triggered=triggered,
            delta_points=delta,
            consecutive_bad_rounds=self.bad_rounds,
            reason_codes=tuple(reasons),
            next_synthetic_ratio_multiplier=0.5 if triggered else 1.0,
            rollback_to_real_only=triggered,
        )
