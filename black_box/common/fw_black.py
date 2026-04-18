"""
File: black_box/common/fw_black.py — Frank-Wolfe Black-Box Adversarial Attack.

PyTorch port of Frank-Wolfe-AdvML/FW_black.py (AAAI'20: Chen et al.,
"A Frank-Wolfe Framework for Efficient and Effective Adversarial Attacks").

Differences vs. the original TF implementation:
  - zeroth-order gradient is estimated via antithetic Gaussian sampling
    in a single batched forward pass (2 * grad_est_batch_size queries / iter).
  - Supports *warm start*: attack(x_start, targets, data_ori) accepts a
    pre-perturbed image (e.g. output of the surrogate WB attack in the Hybrid
    pipeline) while still projecting perturbations into the epsilon-ball
    around the original clean image data_ori.
  - Records per-iteration (loss, cumulative success, cumulative queries) into
    an IterationTracker so the evaluation loop can build success/loss curves.
"""

import logging
import time
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .fw_white import grad_normalization, get_dist
from .metrics import IterationTracker

logger = logging.getLogger(__name__)


class FrankWolfeBlackBoxAttack:
    """
    Black-box Frank-Wolfe attack operating on batch_size = 1 samples.
    Supports targeted / untargeted, L_inf / L_2, warm-start from any starting
    image, adaptive lr decay, and a query budget.
    """

    def __init__(
        self,
        model,
        device: torch.device,
        att_iter: int = 1000,
        grad_est_batch_size: int = 25,
        order=np.inf,
        eps: float = 0.05,
        clip_min: float = 0.0,
        clip_max: float = 1.0,
        targeted: bool = False,
        lr: float = 0.01,
        delta: float = 0.01,
        sensing_type: str = "gaussian",
        q_limit: int = 50000,
        beta1: float = 0.99,
        hist_len: int = 5,
        min_lr: float = 1e-3,
        log_every: int = 50,
    ):
        self.model = model
        self.device = device
        self.att_iter = att_iter
        self.grad_est_batch_size = grad_est_batch_size
        self.ord = order
        self.epsilon = eps
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.targeted = targeted
        self.lr = lr
        self.delta = delta
        self.sensing_type = sensing_type.lower()
        if self.sensing_type not in ("gaussian", "sphere"):
            raise ValueError(f"Unknown sensing_type: {sensing_type}")
        self.q_limit = q_limit
        self.beta1 = beta1
        self.hist_len = hist_len
        self.min_lr = min_lr
        self.log_every = log_every

    # ------------------------------------------------------------------ utils
    @torch.no_grad()
    def _loss_and_eval(self, x: torch.Tensor, y: torch.Tensor):
        """Return (per-sample loss, predicted class == target)."""
        logits = self.model(x)
        per_sample = F.cross_entropy(logits, y, reduction="none")
        pred = torch.argmax(logits, dim=1)
        return per_sample, pred == y

    @torch.no_grad()
    def _estimate_gradient(self, x: torch.Tensor, y: torch.Tensor):
        """
        Antithetic Gaussian finite-difference gradient estimator.

        x: [1, C, H, W]
        y: [1]      (target class for targeted, true class for untargeted)

        Cost: 2 * grad_est_batch_size forward queries.

        q = mean_i ( (f(x + d*u_i) - f(x - d*u_i)) / (2 d) * u_i )
        For sensing_type='sphere', u_i is rescaled to have norm sqrt(D).
        """
        b = self.grad_est_batch_size
        shape = x.shape[1:]
        u = torch.randn(b, *shape, device=self.device, dtype=x.dtype)

        if self.sensing_type == "sphere":
            reduc = tuple(range(1, u.dim()))
            u = u / (u.pow(2).sum(dim=reduc, keepdim=True).sqrt() + 1e-12)
            d = int(np.prod(shape))
            u = u * (d ** 0.5)

        x_plus = (x + self.delta * u).clamp(self.clip_min, self.clip_max)
        x_minus = (x - self.delta * u).clamp(self.clip_min, self.clip_max)
        y_rep = y.expand(b)

        loss_plus = F.cross_entropy(self.model(x_plus), y_rep, reduction="none")
        loss_minus = F.cross_entropy(self.model(x_minus), y_rep, reduction="none")

        coeff = ((loss_plus - loss_minus) / (2.0 * self.delta)).view(b, 1, 1, 1)
        grad = (coeff * u).mean(dim=0, keepdim=True)
        avg_loss = 0.5 * (loss_plus.mean().item() + loss_minus.mean().item())
        return grad, avg_loss

    # --------------------------------------------------------------- one sample
    def _attack_single(
        self,
        x_start: torch.Tensor,
        y_target: torch.Tensor,
        data_ori: torch.Tensor,
        sample_tag: str = "",
    ) -> Tuple[torch.Tensor, int, int, float, bool, IterationTracker]:
        """
        Run the black-box FW attack on a single sample (batch_size=1).

        x_start, data_ori: [1, C, H, W] in [clip_min, clip_max]. x_start may
        equal data_ori (baseline) or be a pre-perturbed image (hybrid).
        y_target: [1] integer class tensor.
        """
        x = x_start.clone()
        ori = data_ori
        m_t = torch.zeros_like(x)

        tracker = IterationTracker(self.att_iter)
        stop_query = 0
        stop_time = 0.0

        init_loss, init_eval = self._loss_and_eval(x, y_target)
        init_success = bool(init_eval.item()) if self.targeted else (
            not bool(init_eval.item())
        )
        init_loss_val = float(init_loss.item())

        dist = get_dist(x, ori, self.ord)
        logger.debug(
            "[%s] Init loss=%.4f dist=%.4f already_success=%s",
            sample_tag, init_loss_val, dist, init_success,
        )

        if init_success:
            # Warm start already fools the model. Record one entry so curves
            # begin at success=True from t=0 and return early.
            tracker.record(0, init_loss_val, True, 0)
            tracker.finalize()
            return x, 0, 0, 0.0, True, tracker

        last_ls = []
        current_lr = self.lr
        start_decay = 0
        sign = 1.0 if self.targeted else -1.0  # targeted -> minimize loss on target class
        success = False

        for it in range(self.att_iter):
            t0 = time.time()

            # Query budget check BEFORE issuing new queries.
            new_queries = 2 * self.grad_est_batch_size
            if stop_query + new_queries > self.q_limit:
                logger.debug(
                    "[%s] query budget reached (%d/%d) at iter %d",
                    sample_tag, stop_query, self.q_limit, it,
                )
                break

            grad, avg_loss_est = self._estimate_gradient(x, y_target)
            stop_query += new_queries

            # Momentum + direction normalization (reuses WB util).
            m_t = m_t * self.beta1 + grad * (1.0 - self.beta1)
            grad_normalized = grad_normalization(m_t, self.ord)

            # FW vertex, direction, step (one-to-one FW_black.py).
            s_t = sign * (-self.epsilon) * grad_normalized + ori
            d_t = s_t - x

            if start_decay == 0:
                lr_t = self.lr
            else:
                lr_t = self.lr / ((it - start_decay + 1) ** 0.5)
            lr_t = max(lr_t, self.min_lr)
            current_lr = lr_t

            new_x = x + lr_t * d_t
            new_x = new_x.clamp(self.clip_min, self.clip_max)
            x = new_x

            stop_time += time.time() - t0

            loss, eval_adv = self._loss_and_eval(x, y_target)
            loss_val = float(loss.item())
            success_step = bool(eval_adv.item()) if self.targeted else (
                not bool(eval_adv.item())
            )

            # Adaptive lr decay: loss has plateaued.
            last_ls.append(loss_val)
            last_ls = last_ls[-self.hist_len :]
            if len(last_ls) == self.hist_len and last_ls[-1] > 0.999 * last_ls[0]:
                if start_decay == 0:
                    start_decay = max(1, it - 1)
                    logger.debug("[%s] start decaying lr at iter %d", sample_tag, it)
                last_ls = []

            tracker.record(it, loss_val, success_step, stop_query)

            if self.log_every and (it + 1) % self.log_every == 0:
                dist = get_dist(x, ori, self.ord)
                logger.info(
                    "[%s] iter %4d/%d | loss=%.4f | lr=%.4f | queries=%d | dist=%.4f",
                    sample_tag, it + 1, self.att_iter, loss_val,
                    current_lr, stop_query, dist,
                )

            if success_step:
                success = True
                stop_iter = it + 1
                tracker.finalize()
                return x, stop_query, stop_iter, stop_time, True, tracker

        stop_iter = tracker._last_t + 1 if tracker._last_t >= 0 else 0
        tracker.finalize()
        return x, stop_query, stop_iter, stop_time, success, tracker

    # ----------------------------------------------------------------- public
    def attack(
        self,
        x_start: torch.Tensor,
        targets: torch.Tensor,
        data_ori: torch.Tensor,
        sample_tag: Optional[str] = None,
    ):
        """
        Attack one (or few) samples sequentially. Batched-Hybrid callers pass
        B=1 per call; the method loops if B>1 but still uses B=1 internally
        (the paper's original FW_black.py is B=1 as well).

        Returns a dict bundle per batch:
          adv:           [B, C, H, W]
          stop_query:    [B]
          stop_iter:     [B]
          stop_time:     [B]
          finished_mask: [B]  bool
          loss_per_iter:    [B, T]
          success_per_iter: [B, T] bool (cumulative)
          query_per_iter:   [B, T]
        """
        B = x_start.shape[0]
        adv_list, sq_list, si_list, st_list, fin_list = [], [], [], [], []
        trackers = []

        for i in range(B):
            tag = sample_tag if sample_tag is not None else f"s{i}"
            adv_i, sq, si, st, fm, tr = self._attack_single(
                x_start[i : i + 1], targets[i : i + 1], data_ori[i : i + 1], tag,
            )
            adv_list.append(adv_i)
            sq_list.append(sq)
            si_list.append(si)
            st_list.append(st)
            fin_list.append(fm)
            trackers.append(tr)

        adv = torch.cat(adv_list, dim=0)
        stop_query = torch.tensor(sq_list, dtype=torch.long)
        stop_iter = torch.tensor(si_list, dtype=torch.long)
        stop_time = torch.tensor(st_list, dtype=torch.float)
        finished = torch.tensor(fin_list, dtype=torch.bool)
        loss_per_iter = torch.stack([t.loss for t in trackers], dim=0)
        success_per_iter = torch.stack([t.success for t in trackers], dim=0)
        # success is cumulative once True — enforce monotonicity via cummax.
        success_per_iter = torch.cummax(success_per_iter.int(), dim=1).values.bool()
        query_per_iter = torch.stack([t.query for t in trackers], dim=0)

        return {
            "adv": adv,
            "stop_query": stop_query,
            "stop_iter": stop_iter,
            "stop_time": stop_time,
            "finished_mask": finished,
            "loss_per_iter": loss_per_iter,
            "success_per_iter": success_per_iter,
            "query_per_iter": query_per_iter,
        }
