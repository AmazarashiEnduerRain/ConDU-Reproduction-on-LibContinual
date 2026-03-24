# -*- coding: utf-8 -*-
"""
@article{zhang2025condu,
    title={Enhanced Continual Learning of Vision-Language Models with Model Fusion},
    author={Zhang, Zicong and others},
    journal={arXiv preprint arXiv:2503.10705},
    year={2025}
}

https://arxiv.org/abs/2503.10705

Adapted from https://github.com/zhangzicong518/ConDU
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import Finetune
from .backbone.clip import tokenize

class ConDU(Finetune):
    """
    Continual Decoupling-Unifying (ConDU) for Vision-Language Models.

    ConDU introduces model fusion for continual learning of VLMs.
    It maintains a unified delta model, task triggers (masks + rescalers),
    and prototype sets throughout the continual learning process.

    Key idea: Instead of keeping separate models per task, ConDU unifies
    all task-specific parameter deltas into a single delta model, and uses
    lightweight task triggers to reconstruct task-specific experts when needed.
    """

    def __init__(self, backbone, feat_dim, num_class, **kwargs):
        super().__init__(backbone, feat_dim, num_class, **kwargs)

        # ---- delta model state (persists across tasks) ----
        # pretrained_state is captured in before_task(task_idx=0), not here,
        # because at __init__ time the backbone may still be on CPU while the
        # trainer moves it to GPU before the first task starts.  Capturing it
        # after .to(device) avoids device-mismatch errors in _compute_delta.
        self.pretrained_state = None   # snapshot of pretrained weights (dict)
        self.unified_delta = {}        # unified delta parameters (dict)
        self.task_masks = []           # per-task boolean masks (list of dict)
        self.task_rescalers = []       # per-task rescaling factors (list of scalar tensor)
        self.prototype_sets = []       # per-task prototypes (list of list[tensor])

    # ------------------------------------------------------------------
    # Delta model core operations
    # (Ported from ConDU/src/delta_models.py)
    # ------------------------------------------------------------------

    def _compute_delta(self):
        """Compute delta model: current backbone state - pretrained state.

        Skips non-float parameters (e.g. int64/uint8 buffers like
        position_ids) that appear in state_dict but are not learnable.

        Returns:
            delta: dict mapping parameter names to delta tensors
        """
        delta = {}
        current_state = self.backbone.state_dict()
        with torch.no_grad():
            for key in self.pretrained_state:
                if self.pretrained_state[key].dtype in (torch.int64, torch.uint8):
                    continue
                delta[key] = current_state[key] - self.pretrained_state[key]
        return delta

    def _apply_delta(self, delta):
        """Apply a delta dict to the pretrained state, return a new CLIP model.

        Creates a deep copy of the backbone, loads (pretrained + delta) into it,
        and returns the copy.  The original self.backbone is not modified.

        Args:
            delta: dict mapping parameter names to delta tensors

        Returns:
            new_model: a deep copy of backbone with pretrained + delta weights
        """
        new_state = {}
        with torch.no_grad():
            for key in self.pretrained_state:
                if key in delta:
                    new_state[key] = self.pretrained_state[key] + delta[key]
                else:
                    new_state[key] = self.pretrained_state[key]
        new_model = copy.deepcopy(self.backbone)
        new_model.load_state_dict(new_state, strict=False)
        return new_model

    @staticmethod
    def _unify_delta_models(delta_models, device):
        """Unify multiple delta dicts into one shared delta + per-task triggers.

        Algorithm (from ConDU paper):
        1. Compute the element-wise mean across all deltas to determine the
           dominant sign direction for each parameter position.
        2. For each position, keep only values that agree with the dominant
           sign, and pick the one with the largest absolute value → unified delta.
        3. Record a boolean mask per task (True where that task's delta was kept).
        4. Compute a scalar rescaler per task so that
           ||unified * mask * rescaler|| ≈ ||original delta|| in L1 sense.

        Args:
            delta_models: list of delta dicts (one per task)
            device: torch device for computation

        Returns:
            unified_delta: dict of unified parameters
            masks: list of dicts (one dict per task, each mapping param name → bool tensor)
            rescalers: list of scalar tensors (one per task)
        """
        num_tasks = len(delta_models)

        # Step 1: collect and compute mean
        sum_param = {}
        for m in range(num_tasks):
            for n in delta_models[m]:
                if n not in sum_param:
                    sum_param[n] = []
                sum_param[n].append(delta_models[m][n].to(device))
        sum_param = {k: torch.stack(v, 0).mean(0) for k, v in sum_param.items()}

        # Step 2 & 3: build unified delta and masks
        unified_delta = {}
        masks_per_param = {}   # {param_name: list of bool tensors, len = num_tasks}
        scales = torch.zeros(num_tasks, device=device)

        for n in sum_param:
            masks_per_param[n] = []
            flag = (sum_param[n] > 0).float() * 2 - 1  # +1 or -1
            param_max = torch.zeros_like(sum_param[n], device=device)
            for m in range(num_tasks):
                param = delta_models[m][n].to(device)
                mask = (param * flag) > 0
                masks_per_param[n].append(mask)
                param_abs = torch.abs(mask * param)
                param_max = torch.where(param_abs > param_max, param_abs, param_max)
                scales[m] += torch.mean(torch.abs(param))
            unified_delta[n] = param_max * flag

        # Step 4: compute rescalers
        new_scales = torch.zeros(num_tasks, device=device)
        for m in range(num_tasks):
            for n in unified_delta:
                p = unified_delta[n] * masks_per_param[n][m]
                new_scales[m] += torch.mean(torch.abs(p))
        rescalers = scales / new_scales

        # Reorganize masks: from {param: [task0, task1, ...]} to [task0_dict, task1_dict, ...]
        masks = []
        for m in range(num_tasks):
            task_mask = {}
            for n in masks_per_param:
                task_mask[n] = masks_per_param[n][m]
            masks.append(task_mask)

        rescalers = [rescalers[m] for m in range(num_tasks)] # correspond to the list form

        return unified_delta, masks, rescalers

    def _decouple_delta(self, task_idx):
        """Reconstruct task-specific delta from unified delta + task triggers.

        delta_recon[n] = unified_delta[n] * mask[n] * rescaler

        Args:
            task_idx: index of the task to reconstruct

        Returns:
            delta_recon: dict mapping parameter names to reconstructed delta tensors
        """
        mask = self.task_masks[task_idx]
        rescaler = self.task_rescalers[task_idx]
        delta_recon = {}
        for n in self.unified_delta:
            delta_recon[n] = self.unified_delta[n] * mask[n] * rescaler
        return delta_recon

    def _load_state_from_delta(self, delta):
        """Load pretrained + delta weights into self.backbone (in-place)."""
        new_state = {}
        with torch.no_grad():
            for key in self.pretrained_state:
                if key in delta:
                    new_state[key] = self.pretrained_state[key] + delta[key]
                else:
                    new_state[key] = self.pretrained_state[key]
        self.backbone.load_state_dict(new_state, strict=False)

    def _reset_to_pretrained(self):
        """Reset backbone to pretrained weights (in-place)."""
        self.backbone.load_state_dict(self.pretrained_state, strict=False)

    def _compute_prototypes(self, train_loader):
        """
        Compute prototypes for the current task's classes.

        Prototype = average of (text_feature + mean_image_feature) / 2,
        computed using the pretrained model.

        Args:
            train_loader: DataLoader for the current task

        Returns:
            prototypes: list of normalized prototype tensors per class
        """

    def before_task(self, task_idx, buffer, train_loader, test_loaders):
        """
        Prepare model for a new task.

        Steps:
        1. On first task: snapshot pretrained weights (backbone is on device now)
        2. Reset model to pretrained weights for fresh fine-tuning
        """
        # Capture pretrained state once, after trainer has moved model to device
        if self.pretrained_state is None:
            self.pretrained_state = copy.deepcopy(self.backbone.state_dict())

        # Each task starts from pretrained weights (not from previous task's finetuned weights)
        self._reset_to_pretrained()

    def observe(self, data):
        """
        Training step: CLIP-style cross-entropy loss.

        Computes image features and text embeddings, then calculates
        cross-entropy loss on the cosine similarity logits.
        """

    def after_task(self, task_idx, buffer, train_loader, test_loaders):
        """
        Post-task processing: compute delta, decouple, unify, compute prototypes.

        Steps:
        1. Compute the current task's delta model
        2. Decouple previously unified delta models using task triggers
        3. Unify all delta models (previous + current) into new unified delta
        4. Compute and store new task triggers
        5. Compute and store class prototypes
        """

    def inference(self, data):
        """
        Inference: task-agnostic evaluation using prototype-guided aggregation.

        Steps:
        1. Compute pretrained image features for test samples
        2. Match against prototypes to determine relevant tasks
        3. Reconstruct top-K task experts and aggregate their predictions
        """

    def forward(self, x):
        ""

    def get_parameters(self, config):
        """Return trainable parameters based on training mode."""