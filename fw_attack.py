"""
fw_attack.py — Frank-Wolfe White-Box Adversarial Attack (PyTorch)

Direct 1:1 port of FW.py and utils.py from the original TensorFlow 1.x
codebase accompanying the AAAI'20 paper:
  "A Frank-Wolfe Framework for Efficient and Effective Adversarial Attacks"
  by Jinghui Chen, Dongruo Zhou, Jinfeng Yi, and Quanquan Gu.

Every step of the algorithm is preserved identically.
The only changes are:
  - tf.placeholder / sess.run  →  PyTorch tensors + autograd
  - tf.nn.softmax_cross_entropy_with_logits  →  F.cross_entropy
  - numpy ops on CPU  →  torch ops on device (GPU/MPS/CPU)
"""

import torch
import torch.nn.functional as F
import numpy as np
import time


# =============================================================================
# Utility functions — direct port from utils.py
# =============================================================================

def norm_ball_proj_inner(eta, order, eps):
    """
    Norm Ball Projection.
    Projects perturbation `eta` back into the Lp ball of radius `eps`.

    Port of utils.py::norm_ball_proj_inner.
    Original code for L1/L2 only handles single-sample correctly
    (it uses `if norm > eps` which is ambiguous for batched arrays).
    This port handles arbitrary batch sizes correctly via element-wise clamping.
    """
    if order == np.inf:
        # Original: eta = np.clip(eta, -eps, eps)
        eta = torch.clamp(eta, -eps, eps)
    elif order in [1, 2]:
        # Original: reduc_ind = list(xrange(1, len(eta.shape)))
        reduc_dims = list(range(1, eta.dim()))
        if order == 1:
            # Original: norm = np.sum(np.abs(eta), axis=..., keepdims=True)
            norm = torch.sum(torch.abs(eta), dim=reduc_dims, keepdim=True)
        elif order == 2:
            # Original: norm = np.sqrt(np.sum(np.square(eta), axis=..., keepdims=True))
            norm = torch.sqrt(torch.sum(eta ** 2, dim=reduc_dims, keepdim=True))

        # Original: if norm > eps: eta = eta * (eps / norm)
        # Batched version: scale down only where norm exceeds eps
        factor = torch.clamp(norm / eps, min=1.0)
        eta = eta / factor
    return eta


def grad_normalization(gradients, order):
    """
    Gradient Normalization.
    Port of utils.py::grad_normalization.
    """
    if order == np.inf:
        # Original: signed_grad = np.sign(gradients)
        signed_grad = torch.sign(gradients)
    elif order in [1, 2]:
        # Original: reduc_ind = list(xrange(1, len(gradients.shape)))
        reduc_dims = list(range(1, gradients.dim()))
        if order == 1:
            # Original: norm = np.sum(np.abs(gradients), axis=..., keepdims=True)
            norm = torch.sum(torch.abs(gradients), dim=reduc_dims, keepdim=True)
        elif order == 2:
            # Original: norm = np.sqrt(np.sum(np.square(gradients), axis=..., keepdims=True))
            norm = torch.sqrt(torch.sum(gradients ** 2, dim=reduc_dims, keepdim=True))
        # Original: signed_grad = gradients / norm
        signed_grad = gradients / norm
    return signed_grad


def get_dist(a, b, order):
    """
    Get Distortion between two tensors.
    Port of utils.py::get_dist.
    """
    diff = a - b
    if order == np.inf:
        # Original: dist = np.max(np.abs(a - b))
        dist = torch.max(torch.abs(diff)).item()
    elif order == 1:
        # Original: dist = np.sum(np.abs(a - b))
        dist = torch.sum(torch.abs(diff)).item()
    elif order == 2:
        # Original: dist = np.sum((a - b)**2)**.5
        dist = torch.sqrt(torch.sum(diff ** 2)).item()
    return dist


# =============================================================================
# FW Attack class — direct port from FW.py
# =============================================================================

class FW:
    """
    Frank-Wolfe White-Box Adversarial Attack.

    Direct port of FW.py from the original TF 1.x codebase.
    Every step of the algorithm is preserved identically:
      1.  Compute gradient of cross-entropy loss w.r.t. input
      2.  Maintain exponential momentum: m_t = beta1*m_t + (1-beta1)*grad
      3.  Normalize gradient by Lp norm
      4.  Compute FW vertex: v_t = -eps * grad_normalized + x_orig
      5.  Compute direction: d_t = v_t - x
      6.  Step: x_new = x + sign * lr * d_t  (sign depends on targeted/untargeted)
      7.  Project back into epsilon-ball around x_orig
      8.  Clip to [clip_min, clip_max]
      9.  Skip already-fooled samples via finished_mask
    """

    def __init__(self, model, device, att_iter=20, batch_size=50,
                 order=np.inf, eps=0.3, clip_min=0, clip_max=1,
                 targeted=True, lr=0.01, beta1=0.99):
        """
        Args:
            model:      PyTorch model that takes [B,C,H,W] in [0,1] and returns logits
            device:     torch.device
            att_iter:   max number of attack iterations (original default: 20)
            batch_size: batch size (original default: 50)
            order:      Lp norm order: np.inf, 1, or 2 (original default: np.inf)
            eps:        perturbation budget (original default: 0.3)
            clip_min:   pixel min (original default: 0)
            clip_max:   pixel max (original default: 1)
            targeted:   True for targeted attack, False for untargeted
            lr:         attack learning rate / step size (original default: 0.01)
            beta1:      momentum parameter (original default: 0.99)
        """
        self.model = model
        self.device = device
        self.att_iter = att_iter
        self.batch_size = batch_size
        self.ord = order
        self.epsilon = eps
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.targeted = targeted
        self.lr = lr
        self.beta1 = beta1

    @torch.no_grad()
    def _get_logits_and_loss(self, inputs, targets):
        """
        Forward pass + loss computation (no gradient tracking).

        Replaces the original:
            loss, losses, eval_adv = sess.run(
                [self.tloss, self.loss, self.eval_adv],
                {self.img: inputs, self.lab: targets}
            )

        Args:
            inputs:  [B, C, H, W] tensor in [0, 1]
            targets: [B] integer class labels

        Returns:
            losses:   [B] per-sample losses
            tloss:    scalar total loss
            eval_adv: [B] boolean — True if predicted class == target class
        """
        logits = self.model(inputs)
        losses = F.cross_entropy(logits, targets, reduction='none')
        tloss = losses.sum()
        pred = torch.argmax(logits, dim=1)
        eval_adv = (pred == targets)
        return losses, tloss, eval_adv

    def _get_grad(self, inputs, targets):
        """
        Compute gradient of loss w.r.t. inputs.

        Replaces the original:
            grad = sess.run(self.gradients, {self.img: inputs, self.lab: targets})

        In the original TF code, self.gradients is computed as:
            tf.gradients(self.loss, self.img)
        where self.loss is the per-sample cross-entropy (not summed).
        tf.gradients returns the sum of gradients across the loss vector,
        which is equivalent to the gradient of the total loss.

        Args:
            inputs:  [B, C, H, W] tensor in [0, 1]
            targets: [B] integer class labels

        Returns:
            grad: [B, C, H, W] gradient tensor
        """
        inputs_var = inputs.clone().detach().requires_grad_(True)
        logits = self.model(inputs_var)
        # Original: self.loss = tf.nn.softmax_cross_entropy_with_logits(...)
        # Original: self.gradients, = tf.gradients(self.loss, self.img)
        # tf.gradients of a vector loss w.r.t input = gradient of sum(loss) w.r.t input
        loss = F.cross_entropy(logits, targets, reduction='sum')
        loss.backward()
        return inputs_var.grad.clone()

    def attack(self, inputs, targets, data_ori):
        """
        Run the Frank-Wolfe attack.

        Direct port of FW.attack() from FW.py.

        Args:
            inputs:   [B, C, H, W] starting images (in [0, 1])
            targets:  [B] target labels (integer class indices)
            data_ori: [B, C, H, W] original clean images

        Returns:
            x:             [B, C, H, W] adversarial images
            stop_time:     [B] per-sample cumulative attack time
            stop_iter:     [B] per-sample iteration count until success
            finished_mask: [B] boolean — True for successfully attacked samples
        """
        # Original: x = np.copy(inputs)
        x = inputs.clone()
        batch_len = len(inputs)

        # Original: stop_time = np.zeros((len(inputs)))
        stop_time = torch.zeros(batch_len, device=self.device)
        # Original: stop_iter = np.zeros((len(inputs)))
        stop_iter = torch.zeros(batch_len, device=self.device)
        # Original: m_t = np.zeros_like(inputs)
        m_t = torch.zeros_like(inputs)

        # Original: loss_init, _, eval_adv = self.eval_image(inputs, targets)
        _, loss_init, eval_adv = self._get_logits_and_loss(inputs, targets)

        # Original: finished_mask = np.logical_not(eval_adv) if not self.targeted else eval_adv
        if not self.targeted:
            finished_mask = ~eval_adv
        else:
            finished_mask = eval_adv.clone()

        # Original: succ_sum = sum(finished_mask)
        succ_sum = finished_mask.sum().item()

        # Original: dist = get_dist(inputs, data_ori, self.ord)
        dist = get_dist(inputs, data_ori, self.ord)

        # Original: print("Init Loss : ...")
        print("Init Loss : % 5.3f, Dist: % 5.3f, Finished: % 3d " % (
            loss_init.item(), dist, succ_sum))

        # Original: if succ_sum == len(inputs): return ...
        if succ_sum == batch_len:
            return x, stop_time, stop_iter, finished_mask

        # Original: last_ls = []; hist_len = 2; min_lr = 1e-3; current_lr = self.lr
        # (last_ls and hist_len are defined but never used in the original code)
        current_lr = self.lr

        # Original: for iteration in range(self.att_iter):
        for iteration in range(self.att_iter):
            start_time = time.time()

            # Original: grad = self.get_grad(x, targets)
            grad = self._get_grad(x, targets)

            # Original: m_t = m_t * self.beta1 + grad * (1 - self.beta1)
            m_t = m_t * self.beta1 + grad * (1 - self.beta1)

            # Original: grad_normalized = grad_normalization(m_t, self.ord)
            grad_normalized = grad_normalization(m_t, self.ord)

            # Original: v_t = - self.epsilon * grad_normalized + data_ori
            v_t = -self.epsilon * grad_normalized + data_ori

            # Original: d_t = v_t - x
            d_t = v_t - x

            # Original: new_x = x + (-1 if not self.targeted else 1) * current_lr * d_t
            sign = -1.0 if not self.targeted else 1.0
            new_x = x + sign * current_lr * d_t

            # Original: new_x = data_ori + norm_ball_proj_inner(new_x - data_ori, self.ord, self.epsilon)
            new_x = data_ori + norm_ball_proj_inner(new_x - data_ori, self.ord, self.epsilon)

            # Original: new_x = np.clip(new_x, self.clip_min, self.clip_max)
            new_x = torch.clamp(new_x, self.clip_min, self.clip_max)

            # Original: mask = finished_mask.reshape(-1, *[1] * 3)
            # Original: x = new_x * (1. - mask) + x * mask
            mask = finished_mask.float().reshape(-1, 1, 1, 1)
            x = new_x * (1.0 - mask) + x * mask

            # Original: stop_time += (time.time() - start_time) * (1. - finished_mask)
            iter_time = time.time() - start_time
            stop_time += iter_time * (1.0 - finished_mask.float())
            # Original: stop_iter += 1 * (1. - finished_mask)
            stop_iter += 1.0 * (1.0 - finished_mask.float())

            # Original: loss, _, eval_adv = self.eval_image(x, targets)
            _, loss, eval_adv = self._get_logits_and_loss(x, targets)

            # Original: tmp = np.logical_not(eval_adv) if not self.targeted else eval_adv
            if not self.targeted:
                tmp = ~eval_adv
            else:
                tmp = eval_adv

            # Original: finished_mask = np.logical_or(finished_mask, tmp)
            finished_mask = finished_mask | tmp
            # Original: succ_sum = sum(finished_mask)
            succ_sum = finished_mask.sum().item()

            # Original: if iteration % 1 == 0: ...
            if iteration % 1 == 0:
                dist = get_dist(x, data_ori, self.ord)
                print("Iter : % 3d, Loss : % 5.3f, Dist: % 5.3f, lr: % 5.3f, Finished: % 3d " % (
                    iteration, loss.item(), dist, current_lr, succ_sum))

            # Original: if succ_sum == len(inputs): break
            if succ_sum == batch_len:
                break

        return x, stop_time, stop_iter, finished_mask
