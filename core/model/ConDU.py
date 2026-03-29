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
        self._all_tasks_registered = False  # True after setup_all_tasks()
        self.total_tasks = 0                # set by setup_all_tasks()

        # ---- inference cache (populated lazily, invalidated on new task) ----
        # Avoids redundant zero-shot weight / delta recomputation across batches.
        self._cache_target_task = None           # which target task the cache is for
        self._cache_zw_pretrained = None         # (feat_dim, C) pretrained zero-shot weights
        self._cache_zw_experts = None            # list of (feat_dim, C) per expert
        self._cache_expert_deltas = None         # list of delta dicts per task
        self._cache_protos_stacked = None        # list of (num_classes_t, dim) tensors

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
        for dl in test_loader.dataloaders:
            dataset = dl.dataset
            self.all_classnames.append(dataset.get_class_names())
            self.all_label_offsets.append(dataset.label_offset)
            self.all_templates.append(
                self._ensure_callable_templates(getattr(dataset, 'templates', []))
            )

    # ------------------------------------------------------------------
    # Helpers: move state dicts between CPU and GPU
    # ------------------------------------------------------------------
    @staticmethod
    def _to_device(state_dict, device):
        """Move all tensors in a state dict to a given device."""
        return {k: v.to(device) for k, v in state_dict.items()}

    # ------------------------------------------------------------------
    # Delta model core operations
    # ------------------------------------------------------------------
    def _compute_delta(self):
        """Compute delta model: current backbone state - pretrained state.

        Skips non-float parameters (e.g. int64/uint8 buffers) that are not learnable.
        Returns delta on CPU to save GPU memory.
        """
        delta = {}
        current_state = self.backbone.state_dict()
        with torch.no_grad():
            for key in self.pretrained_state:
                pretrained_val = self.pretrained_state[key]
                if pretrained_val.dtype in (torch.int64, torch.uint8):
                    continue
                delta[key] = current_state[key].cpu() - pretrained_val
        return delta

    def _apply_delta(self, delta):
        """Apply a delta dict to the pretrained state, return a new CLIP model.

        Creates a deep copy of the backbone, loads (pretrained + delta) into it,
        and returns the copy.  The original self.backbone is not modified.
        Both pretrained_state and delta are on CPU; result model is on self.device.

        Args:
            delta: dict mapping parameter names to delta tensors

        Returns:
            new_model: a deep copy of backbone with pretrained + delta weights
        """
        new_state = {}
        with torch.no_grad():
            for key in self.pretrained_state:
                if key in delta:
                    new_state[key] = (self.pretrained_state[key] + delta[key]).to(self.device)
                else:
                    new_state[key] = self.pretrained_state[key].to(self.device)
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
        # Store everything on CPU to save GPU memory
        masks = []
        for m in range(num_tasks):
            task_mask = {}
            for n in masks_per_param:
                task_mask[n] = masks_per_param[n][m].cpu()
            masks.append(task_mask)

        rescalers = [rescalers[m].cpu() for m in range(num_tasks)]
        unified_delta = {k: v.cpu() for k, v in unified_delta.items()}

        return unified_delta, masks, rescalers

    def _decouple_delta(self, task_idx):
        """Reconstruct task-specific delta from unified delta + task triggers.

        delta_recon[n] = unified_delta[n] * mask[n] * rescaler
        All operands are on CPU; result stays on CPU to save GPU memory.

        Args:
            task_idx: index of the task to reconstruct

        Returns:
            delta_recon: dict mapping parameter names to reconstructed delta tensors (CPU)
        """
        mask = self.task_masks[task_idx]
        rescaler = self.task_rescalers[task_idx] if self.use_rescaler else 1.0
        delta_recon = {}
        for n in self.unified_delta:
            delta_recon[n] = self.unified_delta[n] * mask[n] * rescaler
        return delta_recon

    def _load_state_from_delta(self, delta):
        """Load pretrained + delta weights into self.backbone (in-place).

        Both pretrained_state and delta are on CPU. Writes parameter-by-parameter
        directly into backbone to avoid allocating a full state dict on GPU.
        """
        device = self.device
        param_dict = dict(self.backbone.named_parameters())
        buffer_dict = dict(self.backbone.named_buffers())
        with torch.no_grad():
            for key in self.pretrained_state:
                if key in delta:
                    val = (self.pretrained_state[key] + delta[key]).to(device)
                else:
                    val = self.pretrained_state[key].to(device)
                if key in param_dict:
                    param_dict[key].data.copy_(val)
                elif key in buffer_dict:
                    buffer_dict[key].copy_(val)

    def _reset_to_pretrained(self):
        """Reset backbone to pretrained weights (in-place).

        pretrained_state lives on CPU. Writes parameter-by-parameter
        directly into backbone to avoid allocating a full state dict on GPU.
        """
        device = self.device
        param_dict = dict(self.backbone.named_parameters())
        buffer_dict = dict(self.backbone.named_buffers())
        with torch.no_grad():
            for key in self.pretrained_state:
                val = self.pretrained_state[key].to(device)
                if key in param_dict:
                    param_dict[key].data.copy_(val)
                elif key in buffer_dict:
                    buffer_dict[key].copy_(val)

    def _compute_prototypes(self, train_loader):
        """Compute prototypes for the current task's classes.

        Prototype = (mean_image_feature + mean_text_feature) / 2, normalized.
        Backbone must be in pretrained state when this is called.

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
        # Stored on CPU to save GPU memory; moved to GPU on demand in _load_state_from_delta / _reset_to_pretrained
        if self.pretrained_state is None:
            self.pretrained_state = {k: v.detach().clone().cpu() for k, v in self.backbone.state_dict().items()}

        # Capture per-task metadata from the dataset wrapper
        dataset = train_loader.dataset
        self.current_classnames = dataset.get_class_names()
        self.current_label_offset = dataset.label_offset
        self.current_templates = self._ensure_callable_templates(
            getattr(dataset, 'templates', [])
        )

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
        current_delta = self._compute_delta()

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
        del delta_models  # free intermediate GPU references
        torch.cuda.empty_cache()

        # Step 4: compute prototypes
        if self.expert_prototype:
            # Ablation: use current task's expert for prototype computation
            current_delta = self._decouple_delta(task_idx)
            self._load_state_from_delta(current_delta)
        else:
            # Default: use pretrained model
            self._reset_to_pretrained()
        prototypes = self._compute_prototypes(train_loader)
        # Store prototypes on CPU; moved to GPU on demand during inference
        self.prototype_sets.append([p.cpu() for p in prototypes])

        # Step 5: store per-task metadata for inference
        # Skip if setup_all_tasks() already pre-registered all metadata
        if not self._all_tasks_registered:
            self.all_classnames.append(self.current_classnames)
            self.all_templates.append(self.current_templates)
            self.all_label_offsets.append(self.current_label_offset)

        # Invalidate inference cache (unified_delta / triggers / prototypes changed)
        self._cache_target_task = None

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

    def inference(self, data, task_id=None):
        """Inference: task-aware (specific expert) or task-agnostic (prototype-guided top-K)."""
        images = data['image'].to(self.device)
        labels = data['label'].to(self.device)

        if task_id is not None:
            return self._inference_task_aware(images, labels, task_id)
        else:
            return self._inference_task_agnostic(images, labels)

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

    def _inference_task_agnostic(self, images, labels):
        """Task-agnostic: prototype-guided top-K expert aggregation."""
        batch_size = images.size(0)
        num_tasks = len(self.task_masks)
        logits_num = self.kwargs.get('logits_num', 1)

        # Infer which task's test set this batch comes from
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
            batch_idx = torch.arange(batch_size, device=self.device).view(-1, 1).expand(-1, k_logits)
            selected_logits = logits_all[model_indices, batch_idx]  # (B, k, C)
            cum_logits = selected_logits.mean(dim=1)  # (B, C)

            # Predictions in global label space
            local_pred = torch.argmax(cum_logits, dim=1)
            pred = local_pred + label_offset

        acc = torch.sum(pred == labels).item() / batch_size
        return pred, acc

    def forward(self, x):
        """Standard forward pass (encode image). Not used in ConDU's train/eval loop."""
        return self.backbone.encode_image(x)

    def get_parameters(self, config):
        """Return trainable parameters (all backbone params except logit_scale)."""
        exclude = {"logit_scale"}
        return [{"params": [v for k, v in self.backbone.named_parameters()
                            if k not in exclude]}]