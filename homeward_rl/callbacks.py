"""Extra TensorBoard curves: how episodes end (success, crashed, out of fuel, …) and, in the final
scenario, the arrival scores of the launches."""
from __future__ import annotations

from collections import Counter, deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class OutcomeCallback(BaseCallback):
    """Logs the share of each way episodes end. An outcome gets a curve from the first time it happens
    and keeps it (as 0 % when it stops happening). `known` carries those names over when a run is
    resumed, so curves like outcome/stuck don't just end at the resume point."""

    def __init__(self, window: int = 200, known: set[str] | None = None):
        super().__init__()
        self.outcomes: deque[str] = deque(maxlen=window)
        self.success_days: deque[float] = deque(maxlen=window)
        self.success_fuel: deque[float] = deque(maxlen=window)
        self.seen: set[str] = set(known or ())
        self.scores: dict[str, deque[float]] = {}

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            o = info.get("outcome")
            if o:
                self.outcomes.append(o)
                self.seen.add(o)
                if o == "success":
                    self.success_days.append(info["days"])
                    if "fuel" in info:
                        self.success_fuel.append(info["fuel"])
                for k, v in info.get("scores", {}).items():      # every launch, arrived or not
                    self.scores.setdefault(k, deque(maxlen=self.outcomes.maxlen)).append(v)
        return True

    @staticmethod
    def logged_outcomes(tb_dirs) -> set[str]:
        """Outcome names already in earlier TensorBoard logs of the same run."""
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        names = set()
        for d in tb_dirs:
            ea = EventAccumulator(str(d), size_guidance={"scalars": 1})
            ea.Reload()
            names |= {t.split("/", 1)[1] for t in ea.Tags()["scalars"] if t.startswith("outcome/")}
        return names - {"success_days", "success_fuel_left"}

    def _on_rollout_end(self) -> None:
        if not self.outcomes:
            return
        c, n = Counter(self.outcomes), len(self.outcomes)
        for o in self.seen:
            self.logger.record(f"outcome/{o}", c[o] / n)
        if self.success_days:
            self.logger.record("outcome/success_days", float(np.mean(self.success_days)))
        if self.success_fuel:
            self.logger.record("outcome/success_fuel_left", float(np.mean(self.success_fuel)))
        for k, v in self.scores.items():
            self.logger.record(f"arrival/{k}", float(np.mean(v)))
