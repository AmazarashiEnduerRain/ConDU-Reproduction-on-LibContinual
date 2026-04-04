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

    def __init__(self, backbone, device, **kwargs):
        feat_dim = kwargs.pop('feat_dim', 512)
        num_class = kwargs.pop('num_class', 0)
        super().__init__(backbone, feat_dim, num_class, device=device, **kwargs)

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

        # ---- ablation switches ----
        self.use_rescaler = kwargs.get('use_rescaler', True)
        self.expert_prototype = kwargs.get('expert_prototype', False)

        # ---- per-task metadata (set in before_task, used in observe/after_task) ----
        self.current_classnames = None  # list of class name strings for current task
        self.current_templates = None   # list of template callables for current task
        self.current_label_offset = 0   # label offset for current task
        self.current_text_tokens = None # pre-tokenized text for current task classes

        # ---- stored per-task metadata for inference (indexed by task_id) ----
        self.all_classnames = []    # list of list[str], one per task
        self.all_templates = []     # list of list[callable], one per task
        self.all_label_offsets = [] # list of int, one per task
        self.all_task_names = []    # list of dataset/task names, one per task
        self._all_tasks_registered = False  # True after setup_all_tasks()
        self.total_tasks = 0                # set by setup_all_tasks()
        self.current_task_name = None       # name of current task when available

        # ---- inference cache (populated lazily, invalidated on new task) ----
        # Avoids redundant zero-shot weight / delta recomputation across batches.
        self._cache_target_task = None           # which target task the cache is for
        self._cache_zw_pretrained = None         # (feat_dim, C) pretrained zero-shot weights
        self._cache_zw_experts = None            # list of (feat_dim, C) per expert
        self._cache_expert_deltas = None         # list of delta dicts per task
        self._cache_protos_stacked = None        # list of (num_classes_t, dim) tensors

        # ---- reconstruction diagnosis state ----
        self._latest_finetuned_state = None      # raw finetuned backbone after current task training
        self._latest_finetuned_task = None       # task id of the raw finetuned backbone

    # ------------------------------------------------------------------
    # Full-task metadata registration (for evaluating unseen tasks)
    # ------------------------------------------------------------------

    def setup_all_tasks(self, test_loader):
        """Pre-register metadata (classnames, templates, label_offsets) for ALL tasks.

        Called once before training begins. This allows inference() to work
        for unseen tasks (task-agnostic mode), so the trainer can evaluate
        on all datasets after each session — matching the original ConDU
        eval_MTIL_FT.sh workflow.

        Args:
            test_loader: MultiDatasetContinualDatasets (or ContinualDatasets) with
                         all task dataloaders already created.
        """
        self._all_tasks_registered = True
        self.total_tasks = test_loader.task_num
        self.all_classnames = []
        self.all_templates = []
        self.all_label_offsets = []
        cls_map = getattr(test_loader, 'cls_map', None)
        if isinstance(cls_map, dict):
            self.all_task_names = [str(cls_map.get(i, f"task_{i}")) for i in range(self.total_tasks)]
        else:
            self.all_task_names = [f"task_{i}" for i in range(self.total_tasks)]
        for dl in test_loader.dataloaders:
            dataset = dl.dataset
            self.all_classnames.append(dataset.get_class_names())
            self.all_label_offsets.append(dataset.label_offset)
            self.all_templates.append(
                self._ensure_callable_templates(getattr(dataset, 'templates', []))
            )

    # ------------------------------------------------------------------
    # Delta model core operations
    # ------------------------------------------------------------------
    def _compute_delta(self):
        """Compute delta model: current backbone state - pretrained state.

        Skips non-float parameters (e.g. int64/uint8 buffers) that are not learnable.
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
        rescaler = self.task_rescalers[task_idx] if self.use_rescaler else 1.0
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

    def _load_state_dict_direct(self, state_dict):
        """Load a complete state dict into self.backbone (in-place)."""
        self.backbone.load_state_dict(state_dict, strict=False)

    def _reset_to_pretrained(self):
        """Reset backbone to pretrained weights (in-place)."""
        self.backbone.load_state_dict(self.pretrained_state, strict=False)

    def _compute_prototypes(self, train_loader):
        """Compute prototypes for the current task's classes.

        Prototype = (mean_image_feature + mean_text_feature) / 2, normalized.
        Backbone should already be loaded with the feature source to use for
        prototype extraction:
        - default PTM-based ConDU: pretrained model
        - expert-based ablation: raw finetuned current expert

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
        """Sample at most K images per class to build a few-shot DataLoader.

        Args:
            train_loader: original task DataLoader

        Returns:
            DataLoader with K-shot subset (global labels)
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
        """Prepare model for a new task: snapshot pretrained, capture metadata, reset."""
        # Free inference cache from previous task's evaluation to reclaim GPU memory
        self._cache_target_task = None
        self._cache_zw_pretrained = None
        self._cache_zw_experts = None
        self._cache_expert_deltas = None
        self._cache_protos_stacked = None
        torch.cuda.empty_cache()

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
        if self._all_tasks_registered and task_idx < len(self.all_task_names):
            self.current_task_name = self.all_task_names[task_idx]
        else:
            self.current_task_name = f"task_{task_idx}"

        # Pre-tokenize class texts for observe() — one text per class, done once per task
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
        """Training step: CLIP cross-entropy loss with optional label smoothing.

        Both text and image encoders are updated (whole-mode training).
        """
        images = data['image'].to(self.device)
        labels = data['label'].to(self.device)
        local_labels = labels - self.current_label_offset

        # Text embeddings (recomputed each step so gradients flow through text encoder)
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
        """
        # Step 1: compute current task's delta (backbone is in finetuned state now)
        self._latest_finetuned_state = copy.deepcopy(self.backbone.state_dict())
        self._latest_finetuned_task = task_idx
        current_delta = self._compute_delta()

        raw_expert_prototypes = None
        if self.expert_prototype:
            # Author-confirmed ablation protocol:
            # prototypes for task i are extracted from the individual raw
            # finetuned model trained on task i, before unified reconstruction.
            raw_expert_prototypes = self._compute_prototypes(train_loader)

        # Step 2: reconstruct old tasks' deltas from unified delta + triggers
        delta_models = []
        for old_idx in range(task_idx):
            delta_models.append(self._decouple_delta(old_idx))
        delta_models.append(current_delta)

        # Step 3: unify all deltas into one shared delta + per-task triggers
        unified_delta, masks, rescalers = self._unify_delta_models(
            delta_models, self.device
        )
        self.unified_delta = unified_delta
        self.task_masks = masks
        self.task_rescalers = rescalers

        # Step 4: compute prototypes
        if self.expert_prototype:
            # Keep downstream behavior unchanged: after_task still leaves the
            # backbone at the reconstructed current expert, but prototypes come
            # from the raw finetuned current expert computed above.
            reconstructed_current_delta = self._decouple_delta(task_idx)
            self._load_state_from_delta(reconstructed_current_delta)
            prototypes = raw_expert_prototypes
        else:
            # Default: use pretrained model
            self._reset_to_pretrained()
            prototypes = self._compute_prototypes(train_loader)
        self.prototype_sets.append(prototypes)

        # Step 5: store per-task metadata for inference
        # Skip if setup_all_tasks() already pre-registered all metadata
        if not self._all_tasks_registered:
            self.all_classnames.append(self.current_classnames)
            self.all_templates.append(self.current_templates)
            self.all_label_offsets.append(self.current_label_offset)

        # Invalidate inference cache (unified_delta / triggers / prototypes changed)
        self._cache_target_task = None

    def _eval_state_on_task(self, state_dict, dataloader, target_task, max_batches=None):
        """Evaluate an arbitrary backbone state on a target task with task-aware zeroshot."""
        classnames = self.all_classnames[target_task]
        templates = self.all_templates[target_task]
        label_offset = self.all_label_offsets[target_task]

        self._load_state_dict_direct(state_dict)
        self.backbone.eval()

        with torch.no_grad():
            zeroshot_weights = self._zeroshot_classifier(classnames, templates, self.backbone)

            total = 0
            correct = 0
            for batch_idx, batch in enumerate(dataloader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                image_features = self.backbone.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = 100.0 * image_features @ zeroshot_weights
                pred = torch.argmax(logits, dim=1) + label_offset
                correct += torch.sum(pred == labels).item()
                total += labels.numel()

        if total == 0:
            raise ValueError("Empty dataloader passed to _eval_state_on_task.")
        return 100.0 * correct / total

    def diagnose_reconstruction(self, task_idx, dataloaders_by_task, compare_tasks=None, max_batches=None):
        """Compare raw finetuned current model vs reconstructed current expert.

        This diagnoses whether the unifying/decoupling stage introduces an
        additional degradation beyond the model obtained directly after training.
        """
        if self._latest_finetuned_state is None or self._latest_finetuned_task != task_idx:
            raise ValueError(
                "No raw finetuned snapshot is available for this task. "
                "Run after_task() for the current task before calling diagnose_reconstruction."
            )

        if compare_tasks is None:
            compare_tasks = [0, task_idx] if task_idx > 0 else [0]
        compare_tasks = [int(t) for t in compare_tasks if 0 <= int(t) <= task_idx]
        if not compare_tasks:
            raise ValueError("No valid compare_tasks provided to diagnose_reconstruction.")

        active_state = copy.deepcopy(self.backbone.state_dict())
        try:
            recon_delta = self._decouple_delta(task_idx)
            reconstructed_state = {}
            with torch.no_grad():
                for key in self.pretrained_state:
                    if key in recon_delta:
                        reconstructed_state[key] = self.pretrained_state[key] + recon_delta[key]
                    else:
                        reconstructed_state[key] = self.pretrained_state[key]

            diff_sq = 0.0
            base_sq = 0.0
            max_abs = 0.0
            with torch.no_grad():
                for key, raw_tensor in self._latest_finetuned_state.items():
                    if raw_tensor.dtype in (torch.int64, torch.uint8):
                        continue
                    recon_tensor = reconstructed_state[key]
                    delta = (raw_tensor - recon_tensor).float()
                    diff_sq += torch.sum(delta * delta).item()
                    base_sq += torch.sum(raw_tensor.float() * raw_tensor.float()).item()
                    max_abs = max(max_abs, torch.max(torch.abs(delta)).item())

            task_reports = []
            raw_accs = []
            recon_accs = []
            for t in compare_tasks:
                loader = dataloaders_by_task[t]
                raw_acc = self._eval_state_on_task(self._latest_finetuned_state, loader, t, max_batches=max_batches)
                recon_acc = self._eval_state_on_task(reconstructed_state, loader, t, max_batches=max_batches)
                raw_accs.append(raw_acc)
                recon_accs.append(recon_acc)
                task_reports.append({
                    "task": t,
                    "raw_finetuned_acc": raw_acc,
                    "reconstructed_acc": recon_acc,
                    "drop": raw_acc - recon_acc,
                })

            return {
                "task_idx": task_idx,
                "compare_tasks": compare_tasks,
                "param_l2_diff": diff_sq ** 0.5,
                "param_rel_l2_diff": (diff_sq / base_sq) ** 0.5 if base_sq > 0 else 0.0,
                "param_max_abs_diff": max_abs,
                "raw_avg_acc": sum(raw_accs) / len(raw_accs),
                "reconstructed_avg_acc": sum(recon_accs) / len(recon_accs),
                "avg_drop": (sum(raw_accs) - sum(recon_accs)) / len(raw_accs),
                "task_reports": task_reports,
            }
        finally:
            self._load_state_dict_direct(active_state)

    def _zeroshot_classifier(self, classnames, templates, model):
        """Compute zero-shot weights: per-class text embeddings averaged over templates.

        Returns:
            zeroshot_weights: (feat_dim, num_classes) tensor
        """
        zeroshot_weights = []
        with torch.no_grad():
            for classname in classnames:
                texts = [t(classname) for t in templates]
                text_tokens = tokenize(texts).to(self.device)
                class_embeddings = model.encode_text(text_tokens)
                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
                class_embedding = class_embeddings.mean(dim=0)
                class_embedding = class_embedding / class_embedding.norm()
                zeroshot_weights.append(class_embedding)
        return torch.stack(zeroshot_weights, dim=1)

    def inference(self, data, task_id=None, target_task=None):
        """Inference: task-aware (specific expert) or task-agnostic (prototype-guided top-K)."""
        images = data['image'].to(self.device)
        labels = data['label'].to(self.device)

        if task_id is not None:
            return self._inference_task_aware(images, labels, task_id)
        else:
            return self._inference_task_agnostic(images, labels, target_task=target_task)

    def _inference_task_aware(self, images, labels, task_id):
        """Task-aware: reconstruct task expert, compute zero-shot logits."""
        # Reconstruct task expert
        delta = self._decouple_delta(task_id)
        self._load_state_from_delta(delta)

        classnames = self.all_classnames[task_id]
        templates = self.all_templates[task_id]
        label_offset = self.all_label_offsets[task_id]

        self.backbone.eval()
        with torch.no_grad():
            # Zero-shot classification weights from text encoder
            zeroshot_weights = self._zeroshot_classifier(classnames, templates, self.backbone)

            # Image features
            image_features = self.backbone.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Logits: (B, num_classes) — fixed scale 100.0
            logits = 100.0 * image_features @ zeroshot_weights

            # Predictions in global label space
            local_pred = torch.argmax(logits, dim=1)
            pred = local_pred + label_offset

        acc = torch.sum(pred == labels).item() / images.size(0)
        return pred, acc

    def inference_pretrained_only(self, data, target_task=None):
        """Evaluate a target task with the pretrained CLIP only.

        This matches original ConDU's mixed-eval behavior at session 0, where
        `evaluate()` does not reconstruct any task expert yet and therefore
        falls back to `pretrained_model` for the first seen task.
        """
        images = data['image'].to(self.device)
        labels = data['label'].to(self.device)

        if target_task is None:
            target_task = self._infer_task_from_labels(labels)
        label_offset = self.all_label_offsets[target_task]

        self._ensure_agnostic_cache(target_task)

        self._reset_to_pretrained()
        self.backbone.eval()
        with torch.no_grad():
            image_features = self.backbone.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = 100.0 * image_features @ self._cache_zw_pretrained
            local_pred = torch.argmax(logits, dim=1)
            pred = local_pred + label_offset

        acc = torch.sum(pred == labels).item() / images.size(0)
        return pred, acc

    def _infer_task_from_labels(self, labels):
        """Infer which task a batch belongs to based on global label range.

        Returns task index by checking which label_offset range the labels fall into.
        Assumes all labels in the batch come from the same task.
        """
        label_val = labels[0].item()
        for t in range(len(self.all_label_offsets) - 1, -1, -1):
            if label_val >= self.all_label_offsets[t]:
                return t
        return 0

    def _ensure_agnostic_cache(self, target_task):
        """Build or reuse inference cache (zero-shot weights, deltas, prototypes)
        for the given target task. Invalidated in after_task when model state changes.
        """
        if self._cache_target_task == target_task:
            return  # cache is valid

        num_tasks = len(self.task_masks)
        classnames = self.all_classnames[target_task]
        templates = self.all_templates[target_task]

        with torch.no_grad():
            # Cache decoupled deltas (avoid recomputing from unified each batch)
            self._cache_expert_deltas = [
                self._decouple_delta(t) for t in range(num_tasks)
            ]

            # Cache zero-shot weights: pretrained
            self._reset_to_pretrained()
            self.backbone.eval()
            self._cache_zw_pretrained = self._zeroshot_classifier(
                classnames, templates, self.backbone
            )

            # Cache zero-shot weights: each expert
            self._cache_zw_experts = []
            for t in range(num_tasks):
                self._load_state_from_delta(self._cache_expert_deltas[t])
                self.backbone.eval()
                self._cache_zw_experts.append(
                    self._zeroshot_classifier(classnames, templates, self.backbone)
                )

            # Cache stacked prototypes
            self._cache_protos_stacked = [
                torch.stack(proto_set, dim=0).to(self.device)
                for proto_set in self.prototype_sets
            ]

        self._cache_target_task = target_task


    def _get_agnostic_aggregation_mode(self):
        """Return the configured agnostic logit fusion mode."""
        mode = str(self.kwargs.get('agnostic_aggregation', 'mean')).strip().lower()
        aliases = {
            'avg': 'mean',
            'average': 'mean',
            'equal': 'mean',
            'weighted': 'similarity_weighted',
            'similarity': 'similarity_weighted',
            'cosine': 'similarity_weighted',
            'cosine_weighted': 'similarity_weighted',
            'confidence': 'confidence_weighted',
            'margin': 'confidence_weighted',
            'margin_weighted': 'confidence_weighted',
            'sim_confidence': 'sim_x_confidence',
            'sim_margin': 'sim_x_confidence',
            'combined': 'sim_x_confidence',
        }
        mode = aliases.get(mode, mode)
        valid = {'mean', 'similarity_weighted', 'confidence_weighted', 'sim_x_confidence'}
        if mode not in valid:
            raise ValueError(
                f"Unsupported agnostic_aggregation='{mode}'. "
                f"Use one of: {sorted(valid)}"
            )
        return mode

    def _get_agnostic_weight_temperature(self):
        """Return temperature used to normalize similarity weights."""
        temperature = float(self.kwargs.get('agnostic_weight_temperature', 1.0))
        if temperature <= 0:
            raise ValueError("agnostic_weight_temperature must be > 0.")
        return temperature

    def _get_agnostic_pretrained_score(self):
        """Return the baseline score assigned to the pretrained branch."""
        return float(self.kwargs.get('agnostic_pretrained_score', 0.0))

    def _use_agnostic_dynamic_topk(self):
        """Whether to adaptively prune low-weight models before fusion."""
        return bool(self.kwargs.get('agnostic_dynamic_topk', False))

    def _get_task_name(self, task_idx):
        """Return a human-readable task/dataset name for a task index."""
        if task_idx is None:
            return None
        task_idx = int(task_idx)
        if 0 <= task_idx < len(self.all_task_names):
            return self.all_task_names[task_idx]
        if task_idx == self._latest_finetuned_task and self.current_task_name is not None:
            return self.current_task_name
        return f"task_{task_idx}"

    def _lookup_task_override(self, mapping, target_task):
        """Resolve a task-specific override from a mapping.

        Supported keys:
        - direct task ids: 0, "0", "task_0"
        - direct dataset names: "Flowers"
        - nested dicts under "tasks", "datasets", or "overrides"
        """
        if not isinstance(mapping, dict) or target_task is None:
            return None, None

        target_task = int(target_task)
        task_name = self._get_task_name(target_task)
        direct_candidates = [target_task, str(target_task), f"task_{target_task}"]
        if task_name:
            direct_candidates.extend([task_name, task_name.lower()])

        containers = [(mapping, None)]
        for key in ('datasets', 'tasks', 'overrides'):
            sub_mapping = mapping.get(key)
            if isinstance(sub_mapping, dict):
                containers.append((sub_mapping, key))

        for container, prefix in containers:
            for candidate in direct_candidates:
                if candidate in container:
                    source = f"{prefix}.{candidate}" if prefix else str(candidate)
                    return container[candidate], source

            for candidate in direct_candidates:
                if not isinstance(candidate, str):
                    continue
                cand_lower = candidate.lower()
                for map_key, value in container.items():
                    if isinstance(map_key, str) and map_key.lower() == cand_lower:
                        source = f"{prefix}.{map_key}" if prefix else str(map_key)
                        return value, source

        return None, None

    def _resolve_agnostic_keep_mass(self, target_task=None):
        """Resolve keep-mass, allowing per-task/per-dataset overrides."""
        keep_mass_cfg = self.kwargs.get('agnostic_keep_mass', 1.0)
        source = "global"

        if isinstance(keep_mass_cfg, dict):
            keep_mass, source = self._lookup_task_override(keep_mass_cfg, target_task)
            if keep_mass is None:
                keep_mass = keep_mass_cfg.get('default', 1.0)
                source = "default"
        else:
            keep_mass = keep_mass_cfg

        keep_mass = float(keep_mass)
        if not (0.0 < keep_mass <= 1.0):
            raise ValueError("agnostic_keep_mass must be in (0, 1].")
        return keep_mass, source

    def _get_agnostic_keep_mass(self, target_task=None):
        """Return cumulative normalized weight mass to retain in dynamic gating."""
        keep_mass, _ = self._resolve_agnostic_keep_mass(target_task)
        return keep_mass

    def _resolve_agnostic_min_keep(self, target_task=None):
        """Resolve min-keep, allowing per-task/per-dataset overrides."""
        min_keep_cfg = self.kwargs.get('agnostic_min_keep', 1)
        source = "global"

        if isinstance(min_keep_cfg, dict):
            min_keep, source = self._lookup_task_override(min_keep_cfg, target_task)
            if min_keep is None:
                min_keep = min_keep_cfg.get('default', 1)
                source = "default"
        else:
            min_keep = min_keep_cfg

        min_keep = int(min_keep)
        return max(1, min_keep), source

    def _get_agnostic_min_keep(self, target_task=None):
        """Return minimum number of models to keep after dynamic gating."""
        min_keep, _ = self._resolve_agnostic_min_keep(target_task)
        return min_keep

    def _resolve_agnostic_own_weight_floor(self, target_task=None):
        """Resolve a minimum final weight for the seen-task own expert."""
        floor_cfg = self.kwargs.get('agnostic_own_weight_floor', 0.0)
        source = "global"

        if isinstance(floor_cfg, dict):
            floor_value, source = self._lookup_task_override(floor_cfg, target_task)
            if floor_value is None:
                floor_value = floor_cfg.get('default', 0.0)
                source = "default"
        else:
            floor_value = floor_cfg

        floor_value = float(floor_value)
        if not (0.0 <= floor_value <= 1.0):
            raise ValueError("agnostic_own_weight_floor must be in [0, 1].")
        return floor_value, source

    def _get_agnostic_own_weight_floor(self, target_task=None):
        """Return the minimum allowed final weight for the own expert."""
        floor_value, _ = self._resolve_agnostic_own_weight_floor(target_task)
        return floor_value

    def _preserve_own_expert_in_gate(self):
        """Whether dynamic gating should always keep the seen-task own expert."""
        return bool(self.kwargs.get('agnostic_preserve_own_expert', False))

    def _apply_dynamic_weight_gate(self, weights, selected_models=None, target_task=None):
        """Adaptively prune low-weight models and renormalize.

        The gate keeps the smallest number of models whose cumulative weight
        mass reaches ``agnostic_keep_mass`` (after sorting by weight
        descending), while always keeping at least ``agnostic_min_keep``
        models. This lets the effective number of experts vary by sample.
        """
        if not self._use_agnostic_dynamic_topk() or weights.size(1) <= 1:
            return weights

        keep_mass = self._get_agnostic_keep_mass(target_task)
        min_keep = min(self._get_agnostic_min_keep(target_task), weights.size(1))

        preserve_own = (
            self._preserve_own_expert_in_gate()
            and selected_models is not None
            and target_task is not None
            and int(target_task) < len(self.task_masks)
        )
        own_mask = torch.zeros_like(weights, dtype=torch.bool)
        remaining_weights = weights
        keep_mask = torch.zeros_like(weights, dtype=torch.bool)
        keep_mass_tensor = weights.new_full((weights.size(0),), keep_mass)
        min_keep_remaining = min_keep

        if preserve_own:
            own_model_idx = int(target_task) + 1  # 0 is pretrained, experts start at 1
            own_mask = (selected_models == own_model_idx)
            if own_mask.any():
                # Count the preserved own expert towards both the keep-count and
                # cumulative-mass budget, so min_keep=1 can truly mean "own only".
                keep_mask = keep_mask | own_mask
                remaining_weights = weights.masked_fill(own_mask, 0.0)
                own_weight = (weights * own_mask.to(weights.dtype)).sum(dim=1)
                keep_mass_tensor = torch.clamp(keep_mass_tensor - own_weight, min=0.0)
                min_keep_remaining = max(0, min_keep - 1)

        sorted_weights, sorted_idx = torch.sort(remaining_weights, dim=1, descending=True)
        cumulative = torch.cumsum(sorted_weights, dim=1)
        keep_sorted = cumulative <= keep_mass_tensor.unsqueeze(1)

        # Only include the crossing model when there is still remaining budget
        # (or when min_keep_remaining later forces it). Otherwise we may keep an
        # extra harmful branch even though preserve-own already satisfied the gate.
        cross_needed = keep_mass_tensor > 1e-8
        if cross_needed.any():
            cross_idx = keep_sorted.sum(dim=1).clamp(max=weights.size(1) - 1)
            keep_sorted[cross_needed, cross_idx[cross_needed]] = True

        # Enforce minimum keep count for the *remaining* branches only.
        if min_keep_remaining > 0:
            keep_sorted[:, :min_keep_remaining] = True

        remaining_keep_mask = torch.zeros_like(keep_sorted, dtype=torch.bool)
        remaining_keep_mask.scatter_(1, sorted_idx, keep_sorted)
        keep_mask = keep_mask | remaining_keep_mask

        gated = weights * keep_mask.to(weights.dtype)
        gated_sum = gated.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return gated / gated_sum

    def _apply_own_weight_floor(self, weights, selected_models=None, target_task=None):
        """Raise the own expert to a minimum post-gating weight when needed."""
        if selected_models is None or target_task is None or weights.size(1) <= 1:
            return weights
        if int(target_task) >= len(self.task_masks):
            return weights

        own_floor = self._get_agnostic_own_weight_floor(target_task)
        if own_floor <= 0.0:
            return weights

        own_model_idx = int(target_task) + 1  # 0 is pretrained, experts start at 1
        own_mask = (selected_models == own_model_idx)
        if not own_mask.any():
            return weights

        own_mask_f = own_mask.to(weights.dtype)
        own_weight = (weights * own_mask_f).sum(dim=1, keepdim=True)
        needs_boost = own_weight.squeeze(1) < (own_floor - 1e-8)
        if not needs_boost.any():
            return weights

        adjusted = weights.clone()
        row_mask = needs_boost.unsqueeze(1)
        other_mask_f = 1.0 - own_mask_f
        other_sum = (adjusted * other_mask_f).sum(dim=1, keepdim=True)

        normal_rows = row_mask & (other_sum > 1e-8) & (own_floor < 1.0 - 1e-8)
        if normal_rows.any():
            scale = (1.0 - own_floor) / other_sum.clamp(min=1e-8)
            boosted = adjusted * other_mask_f * scale + own_mask_f * own_floor
            adjusted = torch.where(normal_rows, boosted, adjusted)

        force_own_only = row_mask & ~normal_rows
        if force_own_only.any():
            adjusted = torch.where(force_own_only, own_mask_f, adjusted)

        adjusted_sum = adjusted.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return adjusted / adjusted_sum
        """Aggregate selected logits with configurable weighting strategy.
        
        Supported modes (via "agnostic_aggregation" config):
        - "mean": equal-weight average (original ConDU)
        - “similarity_weighted” : softmax over prototype similarity scores
        - "confidence_weighted": softmax over per-model prediction margin
        - "sim_x_confidence": softmax over (similarity * margin) product

        Args:
            logits_all: tensor of shape (num_models, batch, num_tasks)
            selected_models: tensor of shape(batch, k) with model indices
            session_sims: tensor of shape (batch, num_tasks) used for ranking

        Returns:
            aggregated_logits: tensor of shape (batch, num_classes)
            weights: optional tensor of shape (batch, k) for diagnostics
        """
        row_idx = torch.arange(selected_models.size(0), device=selected_models.device)
        row_idx = row_idx.view(-1, 1).expand_as(selected_models)
        selected_logits = logits_all[selected_models, row_idx]

        mode = self._get_agnostic_aggregation_mode()
        if selected_logits.size(1) == 1:
            weights = torch.ones(
                selected_logits.size(0),
                selected_logits.size(1),
                device=selected_logits.device,
                dtype=selected_logits.dtype,
            )
            return selected_logits.mean(dim=1), weights

        if mode == 'mean':
            weights = torch.full(
                (selected_logits.size(0), selected_logits.size(1)),
                1.0 / selected_logits.size(1),
                device=selected_logits.device,
                dtype=selected_logits.dtype,
            )
            aggregated_logits = (selected_logites * weights.unsqueeze(-1)).sum(dim=1)
            return aggregated_logits,

        temperature = self._get_agnostic_weight_temperature()

        if mode in ('confidence_weighted', 'sim_x_confidence'):
            top2 = selectde_logits.topk(2, dim=1).values
            margins = (top2[:, :, 0] - top2[:, :, 1]).clamp(min=0)

        if mode == 'similarity_weighted':
            scores = self._build_sim_scores(session_sims, selected_models)
            weights = torch.softmax(scores / temperature, dim=1)

        elif mode == 'confidence_weighted':
            weights = torch.softmax(margins / temperature, dim=1)

        elif mode == 'sim_x_confidence':
            sim_scores = self._build_sim_scores(session_sims, selected_models)
            sim_norm = sim_scores - sim_scores.min(dim=1, keepdim=True)[0]

    def _aggregate_agnostic_logits(self, logits_all, selected_models, session_sims, target_task=None):
        """Aggregate selected logits with configurable weighting strategy.

        Supported modes (via ``agnostic_aggregation`` config):
        - ``mean``: equal-weight average (original ConDU)
        - ``similarity_weighted``: softmax over prototype similarity scores
        - ``confidence_weighted``: softmax over per-model prediction margin
        - ``sim_x_confidence``: softmax over (similarity × margin) product

        Args:
            logits_all: tensor of shape (num_models, batch, num_classes)
            selected_models: tensor of shape (batch, k) with model indices
            session_sims: tensor of shape (batch, num_tasks) used for ranking

        Returns:
            aggregated_logits: tensor of shape (batch, num_classes)
            weights: optional tensor of shape (batch, k) for diagnostics
        """
        row_idx = torch.arange(selected_models.size(0), device=selected_models.device)
        row_idx = row_idx.view(-1, 1).expand_as(selected_models)
        selected_logits = logits_all[selected_models, row_idx]  # (B, k, C)

        mode = self._get_agnostic_aggregation_mode()
        if selected_logits.size(1) == 1:
            weights = torch.ones(
                selected_logits.size(0),
                selected_logits.size(1),
                device=selected_logits.device,
                dtype=selected_logits.dtype,
            )
            return selected_logits.mean(dim=1), weights

        if mode == 'mean':
            weights = torch.full(
                (selected_logits.size(0), selected_logits.size(1)),
                1.0 / selected_logits.size(1),
                device=selected_logits.device,
                dtype=selected_logits.dtype,
            )
            aggregated_logits = (selected_logits * weights.unsqueeze(-1)).sum(dim=1)
            return aggregated_logits, weights

        temperature = self._get_agnostic_weight_temperature()

        # --- build per-model scores depending on mode ---
        if mode in ('confidence_weighted', 'sim_x_confidence'):
            # Margin = top1_logit - top2_logit per model per sample
            top2 = selected_logits.topk(2, dim=-1).values  # (B, k, 2)
            margins = (top2[:, :, 0] - top2[:, :, 1]).clamp(min=0)  # (B, k)

        if mode == 'similarity_weighted':
            scores = self._build_sim_scores(session_sims, selected_models)
            weights = torch.softmax(scores / temperature, dim=1)

        elif mode == 'confidence_weighted':
            weights = torch.softmax(margins / temperature, dim=1)

        elif mode == 'sim_x_confidence':
            sim_scores = self._build_sim_scores(session_sims, selected_models)
            # Normalize both to [0,1] range before multiplying
            sim_norm = sim_scores - sim_scores.min(dim=1, keepdim=True)[0]
            sim_max = sim_norm.max(dim=1, keepdim=True)[0].clamp(min=1e-8)
            sim_norm = sim_norm / sim_max

            margin_norm = margins - margins.min(dim=1, keepdim=True)[0]
            margin_max = margin_norm.max(dim=1, keepdim=True)[0].clamp(min=1e-8)
            margin_norm = margin_norm / margin_max

            combined = sim_norm * margin_norm  # (B, k)
            weights = torch.softmax(combined / temperature, dim=1)
        else:
            raise ValueError(f"Unsupported agnostic_aggregation='{mode}'")

        weights = self._apply_dynamic_weight_gate(
            weights,
            selected_models=selected_models,
            target_task=target_task,
        )
        weights = self._apply_own_weight_floor(
            weights,
            selected_models=selected_models,
            target_task=target_task,
        )
        aggregated_logits = (selected_logits * weights.unsqueeze(-1)).sum(dim=1)
        return aggregated_logits, weights

    def _build_sim_scores(self, session_sims, selected_models):
        """Build similarity scores for selected models, including pretrained."""
        pretrained_scores = torch.full(
            (session_sims.size(0), 1),
            self._get_agnostic_pretrained_score(),
            device=session_sims.device,
            dtype=session_sims.dtype,
        )
        all_scores = torch.cat([pretrained_scores, session_sims], dim=1)
        return all_scores.gather(1, selected_models)  # (B, k)

    def _inference_task_agnostic(self, images, labels, target_task=None):
        """Task-agnostic: prototype-guided top-K expert aggregation.

        When ``target_task`` is given, use it directly. This matches the
        original ConDU evaluation scripts, which iterate over target datasets
        explicitly rather than inferring them back from label offsets.
        """
        batch_size = images.size(0)
        num_tasks = len(self.task_masks)
        logits_num = self.kwargs.get('logits_num', 1)

        if target_task is None:
            target_task = getattr(self, '_forced_target_task', None)
        if target_task is None:
            target_task = self._infer_task_from_labels(labels)
        label_offset = self.all_label_offsets[target_task]

        # Build / reuse cache for this target task
        self._ensure_agnostic_cache(target_task)

        with torch.no_grad():
            # ---- Step 1: prototype ranking ----
            if self.expert_prototype:
                # Ablation: compute similarity in each expert's feature space
                session_sims = []
                for t, protos in enumerate(self._cache_protos_stacked):
                    self._load_state_from_delta(self._cache_expert_deltas[t])
                    self.backbone.eval()
                    expert_feat = self.backbone.encode_image(images)
                    expert_feat = expert_feat / expert_feat.norm(dim=-1, keepdim=True)
                    similarities = F.cosine_similarity(
                        expert_feat.unsqueeze(1), protos.unsqueeze(0), dim=2
                    )
                    session_sims.append(similarities.max(dim=1)[0])
            else:
                # Default: compute similarity in pretrained feature space
                self._reset_to_pretrained()
                self.backbone.eval()
                pretrained_image_features = self.backbone.encode_image(images)
                pretrained_image_features = pretrained_image_features / pretrained_image_features.norm(dim=-1, keepdim=True)
                session_sims = []
                for protos in self._cache_protos_stacked:
                    similarities = F.cosine_similarity(
                        pretrained_image_features.unsqueeze(1),
                        protos.unsqueeze(0),
                        dim=2
                    )
                    session_sims.append(similarities.max(dim=1)[0])

            session_sims = torch.stack(session_sims, dim=1)  # (B, num_tasks)

            # Model order: pretrained (index 0) always first, experts sorted by similarity
            sorted_sessions = torch.argsort(session_sims, dim=1, descending=True)
            model_order = torch.cat([
                torch.zeros((batch_size, 1), dtype=torch.long, device=self.device),
                sorted_sessions + 1
            ], dim=1)  # (B, num_tasks + 1)

            # ---- Step 2: all models compute logits ----
            self._reset_to_pretrained()
            self.backbone.eval()
            pretrained_image_features = self.backbone.encode_image(images)
            pretrained_image_features = pretrained_image_features / pretrained_image_features.norm(dim=-1, keepdim=True)
            logits_pretrained = 100.0 * pretrained_image_features @ self._cache_zw_pretrained
            logits_list = [logits_pretrained]

            for t in range(num_tasks):
                self._load_state_from_delta(self._cache_expert_deltas[t])
                self.backbone.eval()
                img_feat = self.backbone.encode_image(images)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                logits_list.append(100.0 * img_feat @ self._cache_zw_experts[t])

            logits_all = torch.stack(logits_list)  # (M, B, C)

            # ---- Step 3: top-K aggregation ----
            k_logits = min(logits_num + 1, model_order.shape[1])
            model_indices = model_order[:, :k_logits]    # (B, k)
            cum_logits, _ = self._aggregate_agnostic_logits(
                logits_all, model_indices, session_sims, target_task=target_task
            )

            # Predictions in global label space
            local_pred = torch.argmax(cum_logits, dim=1)
            pred = local_pred + label_offset

        acc = torch.sum(pred == labels).item() / batch_size
        return pred, acc

    def _inference_task(self, images, labels, target_task=None):
        """Backward-compatible alias for older agnostic call sites."""
        return self._inference_task_agnostic(images, labels, target_task=target_task)

    def diagnose_seen_agnostic(self, dataloader, target_task, max_batches=None):
        """Diagnose why a learned task collapses under task-agnostic inference.

        This method is diagnostic-only: it collects intermediate statistics and
        comparison probes to help us understand and optimize agnostic inference.
        It does not provide any core model capability, so it can be removed
        without affecting the training or inference pipeline itself.

        This is aimed at *seen-task* failures, where task-aware expert accuracy is
        strong but agnostic semantic voting becomes much worse.

        Returned metrics help distinguish between:
        - ranking failure: the task's own expert is rarely selected in top-k
        - aggregation failure: own expert is selected, but averaging with other
          models (especially pretrained) degrades accuracy

        Args:
            dataloader: test dataloader of the target task
            target_task: task index to diagnose (must be a seen task)
            max_batches: optional cap for faster diagnosis

        Returns:
            dict with ranking stats and multiple accuracy probes
        """
        num_tasks = len(self.task_masks)
        if target_task >= num_tasks:
            raise ValueError(
                f"target_task={target_task} is unseen; seen tasks are 0..{num_tasks - 1}"
            )

        logits_num = self.kwargs.get('logits_num', 1)
        aggregation_mode = self._get_agnostic_aggregation_mode()
        label_offset = self.all_label_offsets[target_task]
        own_model_idx = target_task + 1  # 0 is pretrained, experts start from 1

        self._ensure_agnostic_cache(target_task)

        total = 0
        own_rank_sum = 0
        own_rank1_hits = 0
        own_topk_hits = 0
        rank1_expert_counts = [0 for _ in range(num_tasks)]
        topk_expert_counts = [0 for _ in range(num_tasks)]

        correct_pretrained = 0
        correct_own_expert = 0
        correct_rank1_expert = 0
        correct_experts_only = 0
        correct_full_agnostic = 0
        correct_by_expert = [0 for _ in range(num_tasks)]
        correct_imgexp_textpre_by_expert = [0 for _ in range(num_tasks)]
        correct_imgpre_textexp_by_expert = [0 for _ in range(num_tasks)]
        own_correct_total = 0
        own_correct_agnostic_wrong_total = 0
        own_correct_topk_wrong_total = 0
        own_wrong_agnostic_correct_total = 0
        pretrained_wrong_when_own_correct = 0
        rank1_wrong_when_own_correct = 0
        topk_wrong_when_own_correct = 0
        agnostic_wrong_when_own_correct = 0
        agnostic_correct_when_own_wrong = 0
        num_models = num_tasks + 1  # pretrained + experts
        max_logit_sums = [0.0 for _ in range(num_models)]
        correct_logit_sums = [0.0 for _ in range(num_models)]
        margin_sums = [0.0 for _ in range(num_models)]
        entropy_sums = [0.0 for _ in range(num_models)]
        wrong_max_logit_sums = [0.0 for _ in range(num_models)]
        wrong_counts = [0 for _ in range(num_models)]
        full_weight_sums = [0.0 for _ in range(num_models)]
        full_weight_sums_own_correct = [0.0 for _ in range(num_models)]
        full_weight_sums_fail = [0.0 for _ in range(num_models)]
        full_model_kept_sums = [0.0 for _ in range(num_models)]
        full_model_kept_sums_own_correct = [0.0 for _ in range(num_models)]
        full_model_kept_sums_fail = [0.0 for _ in range(num_models)]
        experts_only_weight_sums = [0.0 for _ in range(num_tasks)]
        experts_only_weight_sums_own_correct = [0.0 for _ in range(num_tasks)]
        experts_only_weight_sums_fail = [0.0 for _ in range(num_tasks)]
        experts_only_model_kept_sums = [0.0 for _ in range(num_tasks)]
        experts_only_model_kept_sums_own_correct = [0.0 for _ in range(num_tasks)]
        experts_only_model_kept_sums_fail = [0.0 for _ in range(num_tasks)]
        full_weight_entropy_sum = 0.0
        full_weight_entropy_own_correct_sum = 0.0
        full_weight_entropy_fail_sum = 0.0
        experts_only_weight_entropy_sum = 0.0
        experts_only_weight_entropy_own_correct_sum = 0.0
        experts_only_weight_entropy_fail_sum = 0.0
        full_kept_count_sum = 0.0
        full_kept_count_sum_own_correct = 0.0
        full_kept_count_sum_fail = 0.0
        experts_only_kept_count_sum = 0.0
        experts_only_kept_count_sum_own_correct = 0.0
        experts_only_kept_count_sum_fail = 0.0

        def _accumulate_weight_mass(storage, num_candidates, model_indices, weights, subset_mask=None):
            if subset_mask is not None:
                if not subset_mask.any():
                    return 0
                model_indices = model_indices[subset_mask]
                weights = weights[subset_mask]
                sample_count = subset_mask.sum().item()
            else:
                sample_count = model_indices.size(0)

            binc = torch.zeros(num_candidates, device=self.device, dtype=weights.dtype)
            binc.scatter_add_(0, model_indices.reshape(-1), weights.reshape(-1))
            for idx in range(num_candidates):
                storage[idx] += binc[idx].item()
            return sample_count

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if max_batches is not None and batch_idx >= max_batches:
                    break

                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                local_labels = labels - label_offset
                batch_size = images.size(0)
                total += batch_size

                # ---- Step 1: prototype ranking ----
                if self.expert_prototype:
                    session_sims = []
                    for t, protos in enumerate(self._cache_protos_stacked):
                        self._load_state_from_delta(self._cache_expert_deltas[t])
                        self.backbone.eval()
                        expert_feat = self.backbone.encode_image(images)
                        expert_feat = expert_feat / expert_feat.norm(dim=-1, keepdim=True)
                        similarities = F.cosine_similarity(
                            expert_feat.unsqueeze(1), protos.unsqueeze(0), dim=2
                        )
                        session_sims.append(similarities.max(dim=1)[0])
                else:
                    self._reset_to_pretrained()
                    self.backbone.eval()
                    pretrained_image_features = self.backbone.encode_image(images)
                    pretrained_image_features = pretrained_image_features / pretrained_image_features.norm(dim=-1, keepdim=True)
                    session_sims = []
                    for protos in self._cache_protos_stacked:
                        similarities = F.cosine_similarity(
                            pretrained_image_features.unsqueeze(1),
                            protos.unsqueeze(0),
                            dim=2
                        )
                        session_sims.append(similarities.max(dim=1)[0])

                session_sims = torch.stack(session_sims, dim=1)  # (B, num_tasks)
                sorted_sessions = torch.argsort(session_sims, dim=1, descending=True)
                model_order = torch.cat([
                    torch.zeros((batch_size, 1), dtype=torch.long, device=self.device),
                    sorted_sessions + 1
                ], dim=1)

                own_rank = torch.argmax((sorted_sessions == target_task).to(torch.long), dim=1) + 1
                own_rank_sum += own_rank.sum().item()
                own_rank1_hits += (own_rank == 1).sum().item()

                k_logits = min(logits_num + 1, model_order.shape[1])
                selected_models = model_order[:, :k_logits]
                own_topk_hits += (selected_models == own_model_idx).any(dim=1).sum().item()
                rank1_expert = sorted_sessions[:, 0]
                rank1_counts = torch.bincount(rank1_expert, minlength=num_tasks)
                for t in range(num_tasks):
                    rank1_expert_counts[t] += rank1_counts[t].item()

                # ---- Step 2: all models compute logits ----
                self._reset_to_pretrained()
                self.backbone.eval()
                pretrained_image_features = self.backbone.encode_image(images)
                pretrained_image_features = pretrained_image_features / pretrained_image_features.norm(dim=-1, keepdim=True)
                logits_pretrained = 100.0 * pretrained_image_features @ self._cache_zw_pretrained
                logits_list = [logits_pretrained]
                expert_image_features = []

                for t in range(num_tasks):
                    self._load_state_from_delta(self._cache_expert_deltas[t])
                    self.backbone.eval()
                    img_feat = self.backbone.encode_image(images)
                    img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                    expert_image_features.append(img_feat)
                    logits_list.append(100.0 * img_feat @ self._cache_zw_experts[t])

                logits_all = torch.stack(logits_list)  # (M, B, C)
                batch_arange = torch.arange(batch_size, device=self.device)

                def _accumulate_logit_stats(model_idx, logits):
                    topk_vals = torch.topk(logits, k=min(2, logits.size(1)), dim=1).values
                    max_logit_sums[model_idx] += topk_vals[:, 0].sum().item()
                    if logits.size(1) > 1:
                        margin_sums[model_idx] += (topk_vals[:, 0] - topk_vals[:, 1]).sum().item()
                    correct_logit_sums[model_idx] += logits.gather(1, local_labels.unsqueeze(1)).sum().item()
                    probs = torch.softmax(logits, dim=1)
                    entropy_sums[model_idx] += (
                        -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)
                    ).sum().item()
                    wrong_mask = torch.argmax(logits, dim=1) != local_labels
                    wrong_counts[model_idx] += wrong_mask.sum().item()
                    if wrong_mask.any():
                        wrong_max_logit_sums[model_idx] += topk_vals[wrong_mask, 0].sum().item()

                _accumulate_logit_stats(0, logits_pretrained)
                for t in range(num_tasks):
                    _accumulate_logit_stats(t + 1, logits_all[t + 1])

                # Probe A: pretrained only
                pred_pretrained = torch.argmax(logits_pretrained, dim=1) + label_offset
                correct_pretrained += torch.sum(pred_pretrained == labels).item()

                # Probe B: own expert only
                logits_own = logits_all[own_model_idx]
                pred_own = torch.argmax(logits_own, dim=1) + label_offset
                correct_own_expert += torch.sum(pred_own == labels).item()

                # Probe C: rank-1 selected expert only
                rank1_expert_idx = rank1_expert + 1
                logits_rank1 = logits_all[rank1_expert_idx, batch_arange]
                pred_rank1 = torch.argmax(logits_rank1, dim=1) + label_offset
                correct_rank1_expert += torch.sum(pred_rank1 == labels).item()

                # Probe D: experts-only top-k aggregation (exclude pretrained)
                k_experts = min(logits_num, num_tasks)
                if k_experts > 0:
                    selected_experts_raw = sorted_sessions[:, :k_experts]
                    selected_experts = selected_experts_raw + 1
                    topk_counts = torch.bincount(selected_experts_raw.reshape(-1), minlength=num_tasks)
                    for t in range(num_tasks):
                        topk_expert_counts[t] += topk_counts[t].item()
                    logits_experts_only, expert_only_weights = self._aggregate_agnostic_logits(
                        logits_all, selected_experts, session_sims, target_task=target_task
                    )
                    pred_experts_only = torch.argmax(logits_experts_only, dim=1) + label_offset
                    correct_experts_only += torch.sum(pred_experts_only == labels).item()
                else:
                    pred_experts_only = pred_own
                    expert_only_weights = None

                # Probe E: current agnostic aggregation (pretrained + top-k experts)
                aggregated_logits, full_weights = self._aggregate_agnostic_logits(
                    logits_all, selected_models, session_sims, target_task=target_task
                )
                pred_full = torch.argmax(aggregated_logits, dim=1) + label_offset
                correct_full_agnostic += torch.sum(pred_full == labels).item()

                own_correct_mask = pred_own == labels
                own_wrong_mask = ~own_correct_mask
                topk_wrong_mask = (pred_experts_only != labels) & own_correct_mask
                agnostic_wrong_mask = (pred_full != labels) & own_correct_mask
                agnostic_fix_mask = (pred_full == labels) & own_wrong_mask
                own_correct_total += own_correct_mask.sum().item()
                own_correct_topk_wrong_total += topk_wrong_mask.sum().item()
                own_correct_agnostic_wrong_total += agnostic_wrong_mask.sum().item()
                own_wrong_agnostic_correct_total += agnostic_fix_mask.sum().item()
                pretrained_wrong_when_own_correct += ((pred_pretrained != labels) & own_correct_mask).sum().item()
                rank1_wrong_when_own_correct += ((pred_rank1 != labels) & own_correct_mask).sum().item()
                topk_wrong_when_own_correct += topk_wrong_mask.sum().item()
                agnostic_wrong_when_own_correct += agnostic_wrong_mask.sum().item()
                agnostic_correct_when_own_wrong += agnostic_fix_mask.sum().item()

                _accumulate_weight_mass(full_weight_sums, num_models, selected_models, full_weights)
                _accumulate_weight_mass(
                    full_weight_sums_own_correct, num_models, selected_models, full_weights, own_correct_mask
                )
                _accumulate_weight_mass(
                    full_weight_sums_fail, num_models, selected_models, full_weights, agnostic_wrong_mask
                )
                full_keep_mask = (full_weights > 1e-8).to(full_weights.dtype)
                _accumulate_weight_mass(full_model_kept_sums, num_models, selected_models, full_keep_mask)
                _accumulate_weight_mass(
                    full_model_kept_sums_own_correct, num_models, selected_models, full_keep_mask, own_correct_mask
                )
                _accumulate_weight_mass(
                    full_model_kept_sums_fail, num_models, selected_models, full_keep_mask, agnostic_wrong_mask
                )
                full_kept_count_sum += full_keep_mask.sum(dim=1).sum().item()
                if own_correct_mask.any():
                    full_kept_count_sum_own_correct += full_keep_mask[own_correct_mask].sum(dim=1).sum().item()
                if agnostic_wrong_mask.any():
                    full_kept_count_sum_fail += full_keep_mask[agnostic_wrong_mask].sum(dim=1).sum().item()
                full_weight_entropy_sum += (
                    -(full_weights * torch.log(full_weights.clamp_min(1e-12))).sum(dim=1)
                ).sum().item()
                if own_correct_mask.any():
                    full_weight_entropy_own_correct_sum += (
                        -(full_weights[own_correct_mask] *
                          torch.log(full_weights[own_correct_mask].clamp_min(1e-12))).sum(dim=1)
                    ).sum().item()
                if agnostic_wrong_mask.any():
                    full_weight_entropy_fail_sum += (
                        -(full_weights[agnostic_wrong_mask] *
                          torch.log(full_weights[agnostic_wrong_mask].clamp_min(1e-12))).sum(dim=1)
                    ).sum().item()

                if expert_only_weights is not None:
                    _accumulate_weight_mass(
                        experts_only_weight_sums, num_tasks, selected_experts_raw, expert_only_weights
                    )
                    _accumulate_weight_mass(
                        experts_only_weight_sums_own_correct,
                        num_tasks,
                        selected_experts_raw,
                        expert_only_weights,
                        own_correct_mask,
                    )
                    _accumulate_weight_mass(
                        experts_only_weight_sums_fail,
                        num_tasks,
                        selected_experts_raw,
                        expert_only_weights,
                        topk_wrong_mask,
                    )
                    expert_only_keep_mask = (expert_only_weights > 1e-8).to(expert_only_weights.dtype)
                    _accumulate_weight_mass(
                        experts_only_model_kept_sums, num_tasks, selected_experts_raw, expert_only_keep_mask
                    )
                    _accumulate_weight_mass(
                        experts_only_model_kept_sums_own_correct,
                        num_tasks,
                        selected_experts_raw,
                        expert_only_keep_mask,
                        own_correct_mask,
                    )
                    _accumulate_weight_mass(
                        experts_only_model_kept_sums_fail,
                        num_tasks,
                        selected_experts_raw,
                        expert_only_keep_mask,
                        topk_wrong_mask,
                    )
                    experts_only_kept_count_sum += expert_only_keep_mask.sum(dim=1).sum().item()
                    if own_correct_mask.any():
                        experts_only_kept_count_sum_own_correct += expert_only_keep_mask[own_correct_mask].sum(dim=1).sum().item()
                    if topk_wrong_mask.any():
                        experts_only_kept_count_sum_fail += expert_only_keep_mask[topk_wrong_mask].sum(dim=1).sum().item()
                    experts_only_weight_entropy_sum += (
                        -(expert_only_weights * torch.log(expert_only_weights.clamp_min(1e-12))).sum(dim=1)
                    ).sum().item()
                    if own_correct_mask.any():
                        experts_only_weight_entropy_own_correct_sum += (
                            -(expert_only_weights[own_correct_mask] *
                              torch.log(expert_only_weights[own_correct_mask].clamp_min(1e-12))).sum(dim=1)
                        ).sum().item()
                    if topk_wrong_mask.any():
                        experts_only_weight_entropy_fail_sum += (
                            -(expert_only_weights[topk_wrong_mask] *
                              torch.log(expert_only_weights[topk_wrong_mask].clamp_min(1e-12))).sum(dim=1)
                        ).sum().item()

                for t in range(num_tasks):
                    pred_t = torch.argmax(logits_all[t + 1], dim=1) + label_offset
                    correct_by_expert[t] += torch.sum(pred_t == labels).item()

                    logits_imgexp_textpre = 100.0 * expert_image_features[t] @ self._cache_zw_pretrained
                    pred_imgexp_textpre = torch.argmax(logits_imgexp_textpre, dim=1) + label_offset
                    correct_imgexp_textpre_by_expert[t] += torch.sum(pred_imgexp_textpre == labels).item()

                    logits_imgpre_textexp = 100.0 * pretrained_image_features @ self._cache_zw_experts[t]
                    pred_imgpre_textexp = torch.argmax(logits_imgpre_textexp, dim=1) + label_offset
                    correct_imgpre_textexp_by_expert[t] += torch.sum(pred_imgpre_textexp == labels).item()

        if total == 0:
            raise ValueError("Empty dataloader passed to diagnose_seen_agnostic.")

        expert_accs = [100.0 * c / total for c in correct_by_expert]
        expert_imgexp_textpre_accs = [100.0 * c / total for c in correct_imgexp_textpre_by_expert]
        expert_imgpre_textexp_accs = [100.0 * c / total for c in correct_imgpre_textexp_by_expert]
        rank1_expert_rates = [c / total for c in rank1_expert_counts]
        topk_denom = total * min(logits_num, num_tasks)
        if topk_denom > 0:
            topk_expert_rates = [c / topk_denom for c in topk_expert_counts]
        else:
            topk_expert_rates = [0.0 for _ in range(num_tasks)]
        model_max_logit_mean = [s / total for s in max_logit_sums]
        model_correct_logit_mean = [s / total for s in correct_logit_sums]
        model_margin_mean = [s / total for s in margin_sums]
        model_entropy_mean = [s / total for s in entropy_sums]
        model_wrong_max_logit_mean = [
            (wrong_max_logit_sums[idx] / wrong_counts[idx]) if wrong_counts[idx] > 0 else 0.0
            for idx in range(num_models)
        ]
        full_model_weight_mean = [s / total for s in full_weight_sums]
        full_model_weight_mean_own_correct = [
            (s / own_correct_total) if own_correct_total > 0 else 0.0 for s in full_weight_sums_own_correct
        ]
        full_model_weight_mean_fail = [
            (s / own_correct_agnostic_wrong_total) if own_correct_agnostic_wrong_total > 0 else 0.0
            for s in full_weight_sums_fail
        ]
        full_model_kept_rate = [s / total for s in full_model_kept_sums]
        full_model_kept_rate_own_correct = [
            (s / own_correct_total) if own_correct_total > 0 else 0.0 for s in full_model_kept_sums_own_correct
        ]
        full_model_kept_rate_fail = [
            (s / own_correct_agnostic_wrong_total) if own_correct_agnostic_wrong_total > 0 else 0.0
            for s in full_model_kept_sums_fail
        ]
        if logits_num > 0:
            experts_only_weight_mean = [s / total for s in experts_only_weight_sums]
            experts_only_weight_mean_own_correct = [
                (s / own_correct_total) if own_correct_total > 0 else 0.0
                for s in experts_only_weight_sums_own_correct
            ]
            experts_only_weight_mean_fail = [
                (s / own_correct_topk_wrong_total) if own_correct_topk_wrong_total > 0 else 0.0
                for s in experts_only_weight_sums_fail
            ]
            experts_only_model_kept_rate = [s / total for s in experts_only_model_kept_sums]
            experts_only_model_kept_rate_own_correct = [
                (s / own_correct_total) if own_correct_total > 0 else 0.0
                for s in experts_only_model_kept_sums_own_correct
            ]
            experts_only_model_kept_rate_fail = [
                (s / own_correct_topk_wrong_total) if own_correct_topk_wrong_total > 0 else 0.0
                for s in experts_only_model_kept_sums_fail
            ]
            experts_only_weight_entropy_mean = experts_only_weight_entropy_sum / total
            experts_only_weight_entropy_mean_own_correct = (
                experts_only_weight_entropy_own_correct_sum / own_correct_total
            ) if own_correct_total > 0 else 0.0
            experts_only_weight_entropy_mean_fail = (
                experts_only_weight_entropy_fail_sum / own_correct_topk_wrong_total
            ) if own_correct_topk_wrong_total > 0 else 0.0
        else:
            experts_only_weight_mean = None
            experts_only_weight_mean_own_correct = None
            experts_only_weight_mean_fail = None
            experts_only_model_kept_rate = None
            experts_only_model_kept_rate_own_correct = None
            experts_only_model_kept_rate_fail = None
            experts_only_weight_entropy_mean = None
            experts_only_weight_entropy_mean_own_correct = None
            experts_only_weight_entropy_mean_fail = None
        keep_mass_value, keep_mass_source = self._resolve_agnostic_keep_mass(target_task)
        min_keep_value, min_keep_source = self._resolve_agnostic_min_keep(target_task)
        own_floor_value, own_floor_source = self._resolve_agnostic_own_weight_floor(target_task)

        return {
            "target_task": target_task,
            "target_task_name": self._get_task_name(target_task),
            "num_experts": num_tasks,
            "logits_num": logits_num,
            "agnostic_aggregation": aggregation_mode,
            "agnostic_weight_temperature": self._get_agnostic_weight_temperature() if aggregation_mode != 'mean' else None,
            "agnostic_pretrained_score": self._get_agnostic_pretrained_score() if aggregation_mode in ('similarity_weighted', 'sim_x_confidence') else None,
            "agnostic_dynamic_topk": self._use_agnostic_dynamic_topk(),
            "agnostic_keep_mass": keep_mass_value if self._use_agnostic_dynamic_topk() else None,
            "agnostic_keep_mass_source": keep_mass_source if self._use_agnostic_dynamic_topk() else None,
            "agnostic_min_keep": min_keep_value if self._use_agnostic_dynamic_topk() else None,
            "agnostic_min_keep_source": min_keep_source if self._use_agnostic_dynamic_topk() else None,
            "agnostic_own_weight_floor": own_floor_value,
            "agnostic_own_weight_floor_source": own_floor_source,
            "agnostic_preserve_own_expert": self._preserve_own_expert_in_gate(),
            "own_expert_rank_mean": own_rank_sum / total,
            "own_expert_rank1_rate": own_rank1_hits / total,
            "own_expert_topk_rate": own_topk_hits / total,
            "pretrained_only_acc": 100.0 * correct_pretrained / total,
            "own_expert_only_acc": 100.0 * correct_own_expert / total,
            "rank1_selected_expert_acc": 100.0 * correct_rank1_expert / total,
            "topk_experts_only_acc": 100.0 * correct_experts_only / total if logits_num > 0 else None,
            "agnostic_current_acc": 100.0 * correct_full_agnostic / total,
            "expert_accs": expert_accs,
            "best_fixed_expert_acc": max(expert_accs) if expert_accs else None,
            "rank1_expert_rates": rank1_expert_rates,
            "topk_expert_rates": topk_expert_rates,
            "own_to_topk_drop": (100.0 * correct_own_expert / total) - (100.0 * correct_experts_only / total) if logits_num > 0 else 0.0,
            "topk_to_agnostic_drop": ((100.0 * correct_experts_only / total) - (100.0 * correct_full_agnostic / total)) if logits_num > 0 else 0.0,
            "own_to_agnostic_drop": (100.0 * correct_own_expert / total) - (100.0 * correct_full_agnostic / total),
            "own_correct_count": own_correct_total,
            "pretrained_wrong_when_own_correct_rate": (pretrained_wrong_when_own_correct / own_correct_total) if own_correct_total > 0 else 0.0,
            "rank1_wrong_when_own_correct_rate": (rank1_wrong_when_own_correct / own_correct_total) if own_correct_total > 0 else 0.0,
            "topk_wrong_when_own_correct_rate": (topk_wrong_when_own_correct / own_correct_total) if own_correct_total > 0 else 0.0,
            "agnostic_wrong_when_own_correct_rate": (agnostic_wrong_when_own_correct / own_correct_total) if own_correct_total > 0 else 0.0,
            "agnostic_correct_when_own_wrong_rate": (agnostic_correct_when_own_wrong / total),
            "own_correct_agnostic_wrong_count": own_correct_agnostic_wrong_total,
            "own_correct_topk_wrong_count": own_correct_topk_wrong_total,
            "own_wrong_agnostic_correct_count": own_wrong_agnostic_correct_total,
            "model_max_logit_mean": model_max_logit_mean,
            "model_correct_logit_mean": model_correct_logit_mean,
            "model_margin_mean": model_margin_mean,
            "model_entropy_mean": model_entropy_mean,
            "model_wrong_max_logit_mean": model_wrong_max_logit_mean,
            "full_model_weight_mean": full_model_weight_mean,
            "full_model_weight_mean_own_correct": full_model_weight_mean_own_correct,
            "full_model_weight_mean_fail": full_model_weight_mean_fail,
            "full_model_kept_rate": full_model_kept_rate,
            "full_model_kept_rate_own_correct": full_model_kept_rate_own_correct,
            "full_model_kept_rate_fail": full_model_kept_rate_fail,
            "full_weight_entropy_mean": full_weight_entropy_sum / total,
            "full_weight_entropy_mean_own_correct": (full_weight_entropy_own_correct_sum / own_correct_total) if own_correct_total > 0 else 0.0,
            "full_weight_entropy_mean_fail": (full_weight_entropy_fail_sum / own_correct_agnostic_wrong_total) if own_correct_agnostic_wrong_total > 0 else 0.0,
            "full_kept_count_mean": full_kept_count_sum / total,
            "full_kept_count_mean_own_correct": (full_kept_count_sum_own_correct / own_correct_total) if own_correct_total > 0 else 0.0,
            "full_kept_count_mean_fail": (full_kept_count_sum_fail / own_correct_agnostic_wrong_total) if own_correct_agnostic_wrong_total > 0 else 0.0,
            "experts_only_weight_mean": experts_only_weight_mean,
            "experts_only_weight_mean_own_correct": experts_only_weight_mean_own_correct,
            "experts_only_weight_mean_fail": experts_only_weight_mean_fail,
            "experts_only_model_kept_rate": experts_only_model_kept_rate,
            "experts_only_model_kept_rate_own_correct": experts_only_model_kept_rate_own_correct,
            "experts_only_model_kept_rate_fail": experts_only_model_kept_rate_fail,
            "experts_only_weight_entropy_mean": experts_only_weight_entropy_mean,
            "experts_only_weight_entropy_mean_own_correct": experts_only_weight_entropy_mean_own_correct,
            "experts_only_weight_entropy_mean_fail": experts_only_weight_entropy_mean_fail,
            "experts_only_kept_count_mean": (experts_only_kept_count_sum / total) if logits_num > 0 else None,
            "experts_only_kept_count_mean_own_correct": (experts_only_kept_count_sum_own_correct / own_correct_total) if logits_num > 0 and own_correct_total > 0 else None,
            "experts_only_kept_count_mean_fail": (experts_only_kept_count_sum_fail / own_correct_topk_wrong_total) if logits_num > 0 and own_correct_topk_wrong_total > 0 else None,
            "expert_imgexp_textpre_accs": expert_imgexp_textpre_accs,
            "expert_imgpre_textexp_accs": expert_imgpre_textexp_accs,
        }

    def forward(self, x):
        """Standard forward pass (encode image). Not used in ConDU's train/eval loop."""
        return self.backbone.encode_image(x)

    def get_parameters(self, config):
        """Return optimizer params following the backbone's freeze state.

        This matches original ConDU behavior:
        - FT: all backbone params except ``logit_scale``
        - LoRA: only LoRA params, because non-LoRA params are frozen in the backbone
        """
        exclude = {"logit_scale"}
        return [{"params": [v for k, v in self.backbone.named_parameters()
                            if k not in exclude and v.requires_grad]}]
