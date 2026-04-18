"""
File: black_box/common/metrics.py — Per-iteration tracking and aggregation.

Each sample carries an IterationTracker that records (loss, success, queries)
for every black-box iteration up to max_iter. After an attack finishes early
(success or query-limit hit), the tail is padded with the last-known state so
cross-sample averaging produces a clean curve.
"""

from dataclasses import dataclass, field

import torch


@dataclass
class IterationTracker:
    max_iter: int
    loss: torch.Tensor = field(init=False)
    success: torch.Tensor = field(init=False)
    query: torch.Tensor = field(init=False)
    _last_t: int = -1

    def __post_init__(self):
        self.loss = torch.full((self.max_iter,), float("nan"))
        self.success = torch.zeros(self.max_iter, dtype=torch.bool)
        self.query = torch.zeros(self.max_iter, dtype=torch.long)

    def record(self, t: int, loss: float, success: bool, queries: int) -> None:
        if t >= self.max_iter:
            return
        self.loss[t] = float(loss)
        self.success[t] = bool(success)
        self.query[t] = int(queries)
        self._last_t = t

    def finalize(self) -> None:
        """Pad loss/success/query after the last recorded step with the
        final value so averaging across samples is well-defined."""
        if self._last_t < 0:
            return
        t = self._last_t
        last_loss = float(self.loss[t].item())
        last_succ = bool(self.success[t].item())
        last_q = int(self.query[t].item())
        if t + 1 < self.max_iter:
            self.loss[t + 1 :] = last_loss
            self.success[t + 1 :] = last_succ
            self.query[t + 1 :] = last_q
        # success is cumulative: once True it stays True up to t too (the
        # attack breaks out on success, so earlier records are already valid).


def stack_trackers(trackers):
    """List[IterationTracker] -> (loss[N,T], success[N,T], query[N,T])."""
    loss = torch.stack([t.loss for t in trackers], dim=0)
    success = torch.stack([t.success for t in trackers], dim=0)
    query = torch.stack([t.query for t in trackers], dim=0)
    return loss, success, query
