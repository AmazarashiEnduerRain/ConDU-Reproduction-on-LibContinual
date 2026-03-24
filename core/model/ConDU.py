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
from torch.utils.data import DataLoader
from core.data.dataset import DictTensorDataset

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

        # ---- training config ----
        self.few_shot = kwargs.get('few_shot', 0)       # 0 = full dataset
        self.label_smoothing = kwargs.get('label_smoothing', 0.0)
        self.few_shot_loader = None  # replaced DataLoader when few_shot > 0

        # ---- per-task metadata (set in before_task, used in observe/after_task) ----
        self.current_classnames = None  # list of class name strings for current task
        self.current_templates = None   # list of template callables for current task
        self.current_label_offset = 0   # label offset for current task
        self.current_text_tokens = None # pre-tokenized text for current task classes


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
        """Compute prototypes for the current task's classes.

        Prototype = (mean_image_feature + mean_text_feature) / 2, normalized.
        Computed using the pretrained model (backbone must be in pretrained state
        when this is called).

        Ported from ConDU/src/models/finetune.py lines 162-201.

        Args:
            train_loader: DataLoader for the current task

        Returns:
            prototypes: list of normalized prototype tensors, one per class
        """
        classnames = self.current_classnames
        templates = self.current_templates
        label_offset = self.current_label_offset
        num_classes = len(classnames)
        feat_dim = self.feat_dim

        features_sum = torch.zeros(num_classes, feat_dim, device=self.device)
        sample_counts = torch.zeros(num_classes, dtype=torch.long, device=self.device)

        self.backbone.eval()
        with torch.no_grad():
            # Step 1: accumulate image features per class
            for batch in train_loader:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                # Convert global labels to local (0-based) indices
                local_labels = labels - label_offset

                image_features = self.backbone.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                # Sanity check: catch feat_dim misconfiguration early
                assert image_features.shape[-1] == feat_dim, (
                    f"feat_dim mismatch: config says {feat_dim}, "
                    f"but backbone outputs {image_features.shape[-1]}"
                )

                features_sum.index_add_(0, local_labels, image_features)
                for lb in local_labels:
                    sample_counts[lb] += 1

            # Step 2: compute text features and combine into prototypes
            prototypes = []
            for class_idx, classname in enumerate(classnames):
                texts = [t(classname) for t in templates]
                text_tokens = tokenize(texts).to(self.device)
                text_features = self.backbone.encode_text(text_tokens)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                text_feature_avg = text_features.mean(dim=0)

                if sample_counts[class_idx] > 0:
                    image_feature_avg = features_sum[class_idx] / sample_counts[class_idx]
                    prototype = (image_feature_avg + text_feature_avg) / 2
                else:
                    prototype = text_feature_avg

                prototype = prototype / prototype.norm()
                prototypes.append(prototype)
        return prototypes

    @staticmethod
    def _ensure_callable_templates(templates):
        """Convert template strings from yaml config to callables.

        If templates is empty, falls back to a single generic template.
        """
        if not templates:
            return [lambda c: f"a photo of a {c}."]
        result = []
        for t in templates:
            if isinstance(t, str):
                result.append(lambda c, fmt=t: fmt.format(c=c))
            else:
                # Already a callable (e.g. passed programmatically)
                result.append(t)
        return result

    def _build_few_shot_loader(self, train_loader):
        """Sample at most K images per class from train_loader to build a few-shot DataLoader.

        Mirrors ConDU/src/models/few_shot_finetune.py lines 37-58.
        Labels in the returned loader are global (consistent with libcontinual convention).

        Args:
            train_loader: original task DataLoader (yields dicts with 'image' and 'label')

        Returns:
            DataLoader over a TensorDataset of (image, label) pairs
        """
        few_shot_data = {}  # {global_label: [image_tensor, ...]}
        for batch in train_loader:
            images, labels = batch['image'], batch['label']
            for image, label in zip(images, labels):
                label_int = label.item()
                if label_int not in few_shot_data:
                    few_shot_data[label_int] = []
                if len(few_shot_data[label_int]) < self.few_shot:
                    few_shot_data[label_int].append(image)

        few_shot_images = []
        few_shot_labels = []
        for label, images in few_shot_data.items():
            few_shot_images.extend(images)
            few_shot_labels.extend([label] * len(images))

        few_shot_images = torch.stack(few_shot_images)
        few_shot_labels = torch.tensor(few_shot_labels)
        few_shot_dataset = DictTensorDataset(few_shot_images, few_shot_labels)

        return DataLoader(
            few_shot_dataset,
            batch_size=self.kwargs.get('batch_size', 64),
            shuffle=True,
        )

    def before_task(self, task_idx, buffer, train_loader, test_loaders):
        """
        Prepare model for a new task.

        Steps:
        1. On first task: snapshot pretrained weights (backbone is on device now)
        2. Capture per-task metadata (classnames, templates, label_offset)
        3. If few-shot mode: sample K images per class, build replacement DataLoader
        4. Reset model to pretrained weights for fresh fine-tuning
        """
        # Capture pretrained state once, after trainer has moved model to device
        if self.pretrained_state is None:
            self.pretrained_state = copy.deepcopy(self.backbone.state_dict())

        # Capture per-task metadata from the dataset wrapper
        dataset = train_loader.dataset
        self.current_classnames = dataset.get_class_names()
        self.current_label_offset = dataset.label_offset
        self.current_templates = self._ensure_callable_templates(
            getattr(dataset, 'templates', [])
        )

        # Pre-tokenize class texts for observe() — only needs to be done once per task.
        # Uses the first template to generate one text per class, matching original
        # finetune.py line 99: texts = [template(x) for x in classnames]
        template = self.current_templates[0]
        texts = [template(c) for c in self.current_classnames]
        self.current_text_tokens = tokenize(texts).to(self.device)

        # Few-shot: sample K images per class, store loader for trainer to pick up
        if self.few_shot > 0:
            self.few_shot_loader = self._build_few_shot_loader(train_loader)
        else:
            self.few_shot_loader = None

        # Each task starts from pretrained weights (not from previous task's finetuned weights)
        self._reset_to_pretrained()

    def observe(self, data):
        """
        Training step: CLIP-style cross-entropy loss.

        Mirrors ConDU/src/models/finetune.py lines 137-150.
        In whole-mode training, both text and image encoders are updated.
        Labels are converted from global (libcontinual) to local (0-based) for CE loss.

        Returns:
            pred: predicted class indices (global labels)
            acc: accuracy for this batch (float)
            loss: scalar loss tensor (backward is handled by the trainer)
        """
        images = data['image'].to(self.device)
        labels = data['label'].to(self.device)
        local_labels = labels - self.current_label_offset

        # Text embeddings (re-computed each step so gradients flow through text encoder)
        text_features = self.backbone.encode_text(self.current_text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Image embeddings
        image_features = self.backbone.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # Cosine similarity logits scaled by learned temperature
        logit_scale = self.backbone.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()

        # Cross-entropy loss with optional label smoothing
        loss = F.cross_entropy(logits_per_image, local_labels,
                               label_smoothing=self.label_smoothing)

        # Accuracy (convert predictions back to global labels for consistency)
        pred = torch.argmax(logits_per_image, dim=1) + self.current_label_offset
        acc = torch.sum(pred == labels).item() / images.size(0)

        return pred, acc, loss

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