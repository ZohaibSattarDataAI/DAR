"""Error-trend, drift and stability state encoding used by the DAR controller."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConceptDriftMonitor:
    """Maintain a per-series absolute-error history and encode the DAR state."""

    err_low: float
    err_high: float
    drift_threshold: float
    stability_low: float
    stability_high: float
    errors: list[float] = field(default_factory=list)

    def observe(self, absolute_error: float, pattern_confidence_bucket: int) -> tuple[int, dict[str, int]]:
        self.errors.append(float(absolute_error))
        i = len(self.errors)
        level = 0 if absolute_error < self.err_low else (1 if absolute_error < self.err_high else 2)
        if i >= 10:
            recent = float(np.mean(self.errors[-5:]))
            prior = float(np.mean(self.errors[-10:-5]))
            trend = 0 if recent < prior * 0.95 else (2 if recent > prior * 1.05 else 1)
        else:
            trend = 1
        drift = int(i >= 20 and float(np.mean(self.errors[-20:])) > self.drift_threshold)
        if i >= 3:
            recent_std = float(np.std(self.errors[-10:]))
            stability = 0 if recent_std > self.stability_high else (1 if recent_std > self.stability_low else 2)
        else:
            stability = 1
        state = level + 3 * trend + 9 * drift + 18 * int(pattern_confidence_bucket) + 54 * stability
        return state, {"error_level": level, "trend": trend, "drift": drift, "stability": stability}
