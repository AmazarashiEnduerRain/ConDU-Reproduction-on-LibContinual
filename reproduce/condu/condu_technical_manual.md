# LibContinual-ConDU 复现技术手册

## 1. 文档定位

本文是面向实现层的技术手册，用于系统说明 `LibContinual` 中 ConDU 复现版本的代码结构、算法状态、关键函数、框架改造与配置参数。本文的目标不是重复 README 中的运行说明，而是回答以下三个问题：

1. 当前复现代码究竟如何在 `LibContinual` 中表达 ConDU 的训练、统一、解耦与推理流程。
2. 为了支持 ConDU，原始 `LibContinual` 框架被修改了哪些部分，以及这些修改为什么必要。
3. 当前配置文件中新增的参数分别控制什么行为，应该如何理解它们在实验中的作用。

本文采用以下“规范性来源”原则：

- 以当前代码实现为最高准则，尤其是 `LibContinual/core/model/ConDU.py`、`LibContinual/core/trainer.py`、`LibContinual/core/data/*`、`LibContinual/core/model/backbone/*`、`LibContinual/config/condu.yaml`。
- 以原始 `ConDU/` 仓库作为语义对照，用于解释当前实现与原版脚本、训练流程和评测协议之间的对应关系。

## 2. 复现对象与系统边界

### 2.1 原始 ConDU 的实现特点

原始 ConDU 仓库具有以下实现特征：

- 每个 session 单独运行训练脚本。
- 训练与评估分离，通过文件系统在 session 之间传递 `pretrained.pth`、`unified.pth`、各任务 trigger 与 `prototypes.pth`。
- 评估脚本显式区分：
  - `MTIL` / `few-shot MTIL` 的 mixed 评估。
  - `task-agnostic MTIL` 的 agnostic 评估。
- 算法的核心状态不是“一个不断累积训练的单模型”，而是：
  - 预训练模型 `pretrained model`
  - 统一后的增量模型 `unified delta`
  - 每任务 trigger：`mask + rescaler`
  - 每任务 prototype 集合

### 2.2 LibContinual 复现的系统边界

当前复现不是逐行复制原始 ConDU，而是在 `LibContinual` 的训练器范式中做“语义等价移植”。因此当前版本的基本设计原则是：

- 尽量保留 `LibContinual` 的训练入口与对象组织方式。
- 只在必要位置引入 ConDU 所需的增量逻辑与多数据集逻辑。
- 所有与 ConDU 无关的方法保持原框架兼容。
- 对 task-agnostic 性能崩塌相关的诊断与增强逻辑采取增量实现，而不破坏基础训练主线。

## 3. 代码总览与阅读顺序

建议按下列顺序阅读当前复现代码：

1. `LibContinual/config/condu.yaml`
   先理解多数据集任务定义、训练预算、评测模式和 task-agnostic 参数。
2. `LibContinual/reproduce/condu/scripts/gen_benchmark_configs.py`
   了解五类实验与各类实验对参数的覆盖方式。
3. `LibContinual/core/trainer.py`
   理解 `LibContinual` 如何接入 ConDU 的 iteration-based 训练、全任务评测和诊断逻辑。
4. `LibContinual/core/model/ConDU.py`
   理解算法本体：delta 计算、统一/解耦、prototype、task-aware 与 task-agnostic 推理。
5. `LibContinual/core/data/dataset.py` 与 `LibContinual/core/data/dataloader.py`
   理解“每个数据集就是一个任务”的多数据集范式如何接入原框架。
6. `LibContinual/core/model/backbone/clip.py` 与 `LibContinual/core/model/backbone/transformer.py`
   理解原版 CLIP 对齐、QuickGELU、LoRA 注入与原始模块布局兼容。
7. `LibContinual/core/scheduler.py`
   理解 ConDU 原版 warmup-cosine 调度器为何需要单独实现。

## 4. 总体执行流程

当前实现下，一个完整的 ConDU 训练/评测流程可以概括为：

1. `Trainer` 读取 `condu.yaml` 或自动生成的 `condu_*.yaml`。
2. `Trainer._init_dataloader()` 根据 `dataset: multi-dataset` 走多数据集加载分支，得到“一个任务对应一个数据集”的 dataloader 组。
3. `Trainer._init_model()` 构造 CLIP backbone 与 `ConDU` classifier。
4. `Trainer.train_loop()` 在训练开始前调用 `model.setup_all_tasks(self.test_loader)`，预注册所有任务元数据，以支持未见任务评测。
5. 每个任务开始时调用 `ConDU.before_task()`：
   - 读取当前任务的 `classnames/templates/label_offset`
   - 必要时构造 few-shot loader
   - 将 backbone 重置回预训练权重
6. 训练阶段反复调用 `ConDU.observe()`：
   - 以 CLIP 风格 image-text 对齐损失训练当前任务 expert
7. 任务结束后调用 `ConDU.after_task()`：
   - 计算当前任务 delta
   - 重构旧任务 delta
   - 统一所有 delta
   - 计算当前任务 prototype
8. 评测阶段由 `Trainer._validate_all_tasks()` 在全部任务上评测：
   - mixed 模式：已学任务 task-aware，未学任务 task-agnostic
   - agnostic 模式：全部任务 task-agnostic
   - both 模式：同一 checkpoint 连续执行 mixed 和 agnostic
9. `Trainer` 根据完整 `acc_table` 计算并打印 `Average`、`Last`、`Transfer` 三个 ConDU 指标。

## 5. ConDU 的核心状态与数学对象

### 5.1 长期状态

`ConDU` 的核心不在单步损失，而在跨任务维护的长期状态。当前实现中的关键状态如下：

| 状态名 | 位置 | 含义 |
| :--- | :--- | :--- |
| `pretrained_state` | `ConDU.__init__` / `before_task` | 预训练 CLIP 权重快照，是所有 delta 的参考原点。 |
| `unified_delta` | `ConDU.__init__` / `after_task` | 所有任务统一后的共享增量模型。 |
| `task_masks` | `ConDU.__init__` / `after_task` | 每个任务的参数级布尔 mask，用于从 `unified_delta` 中解耦出该任务 expert。 |
| `task_rescalers` | `ConDU.__init__` / `after_task` | 每个任务的标量缩放因子，使重构 delta 的尺度接近原任务 delta。 |
| `prototype_sets` | `ConDU.__init__` / `after_task` | 每个任务的类 prototype 集合，用于 task-agnostic expert 排序。 |
| `all_classnames` / `all_templates` / `all_label_offsets` | `setup_all_tasks` / `after_task` | 所有任务的文本标签与全局标签偏移，用于零样本分类和全任务评测。 |
| `_cache_*` | `_ensure_agnostic_cache` | task-agnostic 推理缓存，包括 expert delta、zero-shot 权重与 prototype 张量。 |
| `_latest_finetuned_state` | `after_task` | 当前任务训练结束后的“原始 finetuned expert”快照，用于重构诊断。 |

### 5.2 基本公式

当前实现对应的核心对象可以用如下形式表示：

```text
delta_t = theta_t - theta_pre

unified_delta[n]
  = sign(mean_t delta_t[n]) * max_t |delta_t[n]| * 1[sign(delta_t[n]) = sign(mean_t delta_t[n])]

delta_recon_t[n]
  = unified_delta[n] * mask_t[n] * rescaler_t

prototype_{t,c}
  = normalize( ( mean_image_feature_{t,c} + mean_text_feature_{t,c} ) / 2 )
```

其中：

- `theta_pre` 是预训练 CLIP 权重。
- `theta_t` 是当前任务训练结束后的模型权重。
- `n` 表示参数位置（也即参数名）。
- `mask_t[n]` 记录该任务在 unified delta 中采用与未采用的参数。
- `rescaler_t` 用于补偿统一后 delta 范数变化。

## 6. `core/model/ConDU.py` 函数级说明

本节以 `LibContinual/core/model/ConDU.py` 为中心，对各函数作用进行实现级说明。

### 6.1 状态初始化与任务元数据注册

| 函数 | 作用 | 关键输入/输出 | 备注 |
| :--- | :--- | :--- | :--- |
| `__init__(backbone, device, **kwargs)` | 初始化长期状态、任务配置、ablation 开关、缓存与诊断状态。 | 输入为 CLIP backbone 与 classifier kwargs；输出为 `ConDU` 实例。 | `pretrained_state` 不在这里保存，而在 `before_task(task_idx=0)` 保存，以避免 device 不一致。 |
| `setup_all_tasks(test_loader)` | 预注册全部任务的 `classnames/templates/label_offset`。 | 输入是 `MultiDatasetContinualDatasets` 测试对象。 | 这是全任务评测的前置条件，不直接参与 delta 学习。 |
| `_ensure_callable_templates(templates)` | 将 YAML 中的模板字符串统一转为可调用模板函数。 | 输入为字符串列表或可调用列表；输出为 callables。 | 如果未提供模板，则回退到通用模板。 |

### 6.2 delta 计算、统一与解耦

| 函数 | 作用 | 关键输入/输出 | 备注 |
| :--- | :--- | :--- | :--- |
| `_compute_delta()` | 计算当前任务 finetuned 权重与预训练权重之差。 | 输出 `delta: Dict[str, Tensor]`。 | 自动跳过 `int64/uint8` 等非浮点 buffer。 |
| `_apply_delta(delta)` | 生成“预训练权重 + 指定 delta”的新模型副本。 | 输入单个 delta；输出新的 CLIP 模型。 | 当前主线主要使用 `_load_state_from_delta` 原地切换，此函数更偏工具函数。 |
| `_unify_delta_models(delta_models, device)` | 将多个任务 delta 统一为共享 `unified_delta`，并生成每任务的 `mask` 与 `rescaler`。 | 输入为若干 delta dict；输出 `unified_delta, masks, rescalers`。 | 这是 ConDU 算法的核心函数之一，对应论文中的 unifying。 |
| `_decouple_delta(task_idx)` | 从 `unified_delta + trigger` 重构某任务 delta。 | 输出 `delta_recon_t`。 | 对应论文中的 decoupling。 |
| `_load_state_from_delta(delta)` | 将 `pretrained_state + delta` 原地加载进当前 backbone。 | 无返回值。 | task-aware 推理、expert 缓存和 expert-prototype ablation 都依赖它。 |
| `_load_state_dict_direct(state_dict)` | 直接把完整 `state_dict` 加载进 backbone。 | 无返回值。 | 主要用于重构诊断。 |
| `_reset_to_pretrained()` | 将 backbone 恢复为预训练权重。 | 无返回值。 | 训练前重置、默认 prototype 计算和 task-agnostic 推理都依赖它。 |

#### 统一函数 `_unify_delta_models()` 的语义解释

当前实现沿用原始 `ConDU/src/delta_models.py` 的语义：

1. 对所有任务 delta 做逐元素均值，确定每个参数位置的“主导符号”。
2. 仅保留与主导符号一致的任务更新。
3. 在这些一致更新中，取绝对值最大的那个作为 unified delta 的该位置值。
4. 为每个任务记录该位置是否被其保留到 unified delta 中，形成 `mask`。
5. 通过原始 delta 范数与重构 delta 范数的比例，计算 `rescaler`。

该设计的本质不是简单平均，而是“方向一致性筛选 + 极值保留 + 任务级尺度补偿”。

### 6.3 prototype、few-shot 与任务准备

| 函数 | 作用 | 关键输入/输出 | 备注 |
| :--- | :--- | :--- | :--- |
| `_compute_prototypes(train_loader)` | 计算当前任务每个类的 prototype。 | 输出为当前任务的 prototype 列表。 | 采用“该类图像特征均值 + 文本特征均值”再归一化。 |
| `_build_few_shot_loader(train_loader)` | 从原训练集按类最多采样 `K` 张图像，构造 few-shot dataloader。 | 输出为替换训练 loader。 | 对应原始 `few_shot_finetune.py` 中的子集采样逻辑。 |
| `before_task(task_idx, buffer, train_loader, test_loaders)` | 每个任务开始前的统一准备入口。 | 更新当前任务元数据，必要时生成 few-shot loader，并重置 backbone。 | 这是 ConDU 生命周期的“任务初始化”钩子。 |

#### `_compute_prototypes()` 的设计要点

- 默认情况下，prototype 在预训练模型特征空间中计算。这对应 ConDU 的 PTM-based prototype 语义。
- 当 `expert_prototype=True` 时，prototype 在当前 raw expert 特征空间中计算，用于 expert-based ablation。
- 当前实现额外加入了 `feat_dim` 断言，以避免 backbone 输出维度与配置不一致时静默出错。

#### `before_task()` 的设计要点

`before_task()` 有四个关键作用：

1. 清空上一任务留下的 task-agnostic 缓存。
2. 在 `task_idx == 0` 时捕获预训练权重快照。
3. 从当前数据集包装器中读取：
   - `classnames`
   - `templates`
   - `label_offset`
4. 若处于 few-shot 实验，则提前构造 `few_shot_loader`，供 `Trainer` 在该任务中替换原训练集。

需要特别注意的是：

- 训练时预先 tokenize 的文本只使用一个模板，这对应原版训练路径。
- 评测时 `_zeroshot_classifier()` 仍然会对当前任务的全部模板做平均。

### 6.4 训练生命周期函数

| 函数 | 作用 | 关键输入/输出 | 备注 |
| :--- | :--- | :--- | :--- |
| `observe(data)` | 单步训练：图像编码、文本编码、构造 CLIP logits、计算交叉熵。 | 输出 `pred, acc, loss`。 | ConDU 的创新不在单步损失，而在任务结束后的 delta 统一与推理机制。 |
| `after_task(task_idx, buffer, train_loader, test_loaders)` | 任务结束后的核心后处理。 | 更新 unified delta、任务 trigger、prototype 与推理缓存。 | 这是 ConDU 算法的第二个核心函数。 |

#### `observe()` 的语义

`observe()` 的训练目标本质上仍是 CLIP 风格的 image-text 对齐分类：

```text
text_features  = encode_text(current_text_tokens)
image_features = encode_image(images)
logits         = exp(logit_scale) * image_features @ text_features^T
loss           = CE(logits, local_labels)
```

其中 `local_labels = global_labels - current_label_offset`，因为多数据集范式下全局标签是连续的，而当前任务内部训练应当落回本任务局部类别空间。

#### `after_task()` 的语义

`after_task()` 完整承担“把当前任务 expert 吸收进长期状态”的职责，可分为以下步骤：

1. 保存当前任务刚训练完的 raw finetuned state 到 `_latest_finetuned_state`。
2. 计算当前任务 delta。
3. 通过 `_decouple_delta()` 重构旧任务 delta。
4. 调用 `_unify_delta_models()` 统一所有 delta，更新：
   - `unified_delta`
   - `task_masks`
   - `task_rescalers`
5. 计算当前任务 prototype：
   - 默认在预训练特征空间中计算。
   - `expert_prototype=True` 时在 raw expert 特征空间中计算。
6. 追加当前任务 prototype 到 `prototype_sets`。
7. 失效所有 task-agnostic 缓存。

如果把 `observe()` 看作“训练当前 expert”，那么 `after_task()` 才是“把当前 expert 压缩并并入 ConDU 长期结构”的关键。

### 6.5 推理与评测主链

| 函数 | 作用 | 关键输入/输出 | 备注 |
| :--- | :--- | :--- | :--- |
| `_eval_state_on_task(state_dict, dataloader, target_task, max_batches=None)` | 用任意 backbone 状态在目标任务上做 task-aware 零样本评估。 | 返回准确率。 | 主要服务于重构诊断。 |
| `diagnose_reconstruction(task_idx, dataloaders_by_task, compare_tasks=None, max_batches=None)` | 比较 raw finetuned expert 与 reconstructed expert 的性能差距。 | 返回参数差异和准确率差异报告。 | 纯诊断，不影响主流程。 |
| `_zeroshot_classifier(classnames, templates, model)` | 根据类名与模板生成零样本文本分类器权重。 | 输出 `(feat_dim, num_classes)` 文本权重矩阵。 | task-aware 与 task-agnostic 推理的共同基础。 |
| `inference(data, task_id=None, target_task=None)` | 推理总入口。 | task-aware 时走 `_inference_task_aware()`；否则走 `_inference_task_agnostic()`。 | 是 `Trainer` 默认调用的推理接口。 |
| `_inference_task_aware(images, labels, task_id)` | 重构指定任务 expert，并在该 expert 上做零样本分类。 | 返回 `pred, acc`。 | 可视为给定 task id 条件下的上界。 |
| `inference_pretrained_only(data, target_task=None)` | 仅用预训练 CLIP 对目标任务评测。 | 返回 `pred, acc`。 | 用于对齐原版 session 0 的 mixed 评测行为。 |
| `_infer_task_from_labels(labels)` | 根据全局标签区间反推当前 batch 对应任务。 | 返回任务编号。 | 因为 `LibContinual` 的评测入口只给 batch，不显式给 dataset 名称。 |
| `_ensure_agnostic_cache(target_task)` | 构造或复用 task-agnostic 推理缓存。 | 无返回值。 | 缓存 expert delta、zero-shot 权重与 prototype stack，避免每个 batch 重算。 |
| `_inference_task_agnostic(images, labels, target_task=None)` | 执行 prototype 引导的 task-agnostic 推理。 | 返回 `pred, acc`。 | 是 ConDU 的第三个核心函数。 |
| `_inference_task(images, labels, target_task=None)` | 向后兼容别名。 | 调用 `_inference_task_agnostic()`。 | 主要用于兼容旧调用路径。 |

#### `inference_pretrained_only()` 的特殊性

当前实现专门保留了 `inference_pretrained_only()`，原因是原版 `ConDU/src/models/evaluation.py` 在 `session == 0` 的 mixed 评测中并不会重构任何 expert，而是直接用预训练模型评测第一个已学任务。因此：

- 若要严格对齐原版混合评测行为，session 0 的 seen task 不能直接使用 task-aware expert。
- `Trainer._validate_all_tasks()` 中专门保留了这一分支。

### 6.6 task-agnostic 融合与动态门控辅助函数

这一组函数构成了当前实现中最复杂、也是对复现工作最重要的扩展区域。

| 函数 | 作用 | 备注 |
| :--- | :--- | :--- |
| `_get_agnostic_aggregation_mode()` | 解析聚合模式并处理别名。 | 支持 `mean`、`similarity_weighted`、`confidence_weighted`、`sim_x_confidence`。 |
| `_get_agnostic_weight_temperature()` | 读取权重 softmax 温度。 | 要求严格大于 0。 |
| `_get_agnostic_pretrained_score()` | 读取预训练分支的基准分数。 | 仅在加权聚合中使用。 |
| `_use_agnostic_dynamic_topk()` | 是否启用动态门控。 | 若关闭，则只做固定 top-k 融合。 |
| `_get_task_name()` | 将任务编号转为人类可读的数据集名。 | 便于 per-task override 与诊断输出。 |
| `_lookup_task_override()` | 从映射配置中解析 task/dataset 专属覆盖值。 | 支持 `task_0`、整数索引、数据集名称等多种键。 |
| `_resolve_agnostic_keep_mass()` / `_get_agnostic_keep_mass()` | 解析动态门控的累计保留权重。 | 支持全局值与按任务覆盖。 |
| `_resolve_agnostic_min_keep()` / `_get_agnostic_min_keep()` | 解析动态门控的最少保留模型数。 | 支持全局值与按任务覆盖。 |
| `_resolve_agnostic_own_weight_floor()` / `_get_agnostic_own_weight_floor()` | 解析 own expert 的最小最终权重。 | 支持全局值与按任务覆盖。 |
| `_preserve_own_expert_in_gate()` | 控制动态门控中是否强制保留 own expert。 | 用于抑制 own expert 被错误裁剪。 |
| `_apply_dynamic_weight_gate(weights, selected_models, target_task)` | 根据累计权重阈值和最小保留数做动态裁剪与重归一化。 | 是当前 task-agnostic 改进的核心之一。 |
| `_apply_own_weight_floor(weights, selected_models, target_task)` | 若 own expert 权重过低，则提升到给定下限。 | 与动态门控共同抑制 harmful off-task experts。 |
| `_build_sim_scores(session_sims, selected_models)` | 为已选模型构造 similarity 分数。 | 将 pretrained 分支作为索引 0 合并进分数矩阵。 |
| `_aggregate_agnostic_logits(logits_all, selected_models, session_sims, target_task)` | 对已选模型 logits 做融合。 | 先按策略生成权重，再可选动态门控与 own-weight floor。 |
| `diagnose_seen_agnostic(dataloader, target_task, max_batches=None)` | 对已学任务的 task-agnostic 崩塌做输出层诊断。 | 纯诊断函数，不参与训练与推理主链。 |

#### `_aggregate_agnostic_logits()` 的四种聚合模式

当前实现支持以下四种模式：

1. `mean`
   - 原版 ConDU 的等权平均。
   - 形式最简单，但容易受 harmful off-task experts 拖累。
2. `similarity_weighted`
   - 使用 prototype similarity 经过 softmax 后作为权重。
3. `confidence_weighted`
   - 使用每个候选模型当前样本的 margin（top1-top2 logit 差）作为权重。
4. `sim_x_confidence`
   - 将 similarity 与 confidence 分别归一化后相乘，再做 softmax。

无论使用哪种模式，只要启用了：

- `agnostic_dynamic_topk`
- `agnostic_own_weight_floor`
- `agnostic_preserve_own_expert`

聚合权重都还会经过额外的门控修正。

### 6.7 `task-agnostic` 推理主链 `_inference_task_agnostic()`

该函数的执行逻辑可概括为：

```text
1. 读取 target_task，并建立针对该任务标签空间的缓存。
2. 使用 prototype similarity 对所有任务 expert 排序。
3. 构造模型顺序：
   model 0 = pretrained
   model 1..N = experts ordered by similarity
4. 让 pretrained 与所有 experts 都在 target_task 的标签空间上计算 logits。
5. 取 pretrained + top-k experts。
6. 按聚合策略融合 logits。
7. 将局部预测加回 target_task 的 label_offset，得到全局标签预测。
```

需要注意的几个实现细节：

- `logits_num` 表示“额外 expert 数量”，因此真正参与聚合的候选数是 `logits_num + 1`，其中 `+1` 来自 pretrained 分支。
- `target_task` 用于确定当前评测所处的数据集标签空间，而不是用于直接指定使用哪个 expert。
- 当 `expert_prototype=True` 时，prototype similarity 在各 expert 自己的特征空间中计算；默认情况下在 pretrained 特征空间中计算。

### 6.8 接口函数

| 函数 | 作用 | 备注 |
| :--- | :--- | :--- |
| `forward(x)` | 返回 `backbone.encode_image(x)`。 | 在 ConDU 主流程中几乎不直接使用，仅保留标准前向接口。 |
| `get_parameters(config)` | 返回优化器应更新的参数。 | 显式排除 `logit_scale`；FT 时返回全量可训练 backbone 参数，LoRA 时由于 `freeze_non_lora_params()` 已冻结其余参数，因此仅返回 LoRA 参数。 |

## 7. 相对原 `LibContinual` 框架的主要改造

### 7.1 数据与任务组织层

| 文件 | 原框架假设 | 当前改造 | 改造目的 |
| :--- | :--- | :--- | :--- |
| `core/data/dataset.py` | 单一数据集按类别切分为多个 task。 | 新增 `_TV_DATASET_REGISTRY`、`TorchvisionDatasetWrapper`、`MultiDatasetContinualDatasets`、`DictTensorDataset`。 | 支持“每个数据集就是一个 task”的 ConDU 多数据集范式，并保持 trainer 接口兼容。 |
| `core/data/dataloader.py` | 只需单数据集 continual dataloader。 | 新增 `get_multi_dataset_dataloader()` 与 `get_all_test_loaders()`。 | 支持 ConDU 的多数据集训练和全任务评测。 |
| `core/data/custom_transforms.py` | 以原框架视觉 backbone 为主。 | 新增 `_clip_train_transform`、`_clip_eval_transform`、`_clip_compose`，并区分裸函数与工厂函数型 transform。 | 以 YAML 方式对齐 CLIP 原生预处理，而非在代码中硬编码。 |

#### 多数据集包装的核心思想

`MultiDatasetContinualDatasets` 的关键设计是：

- 对外仍然提供与 `ContinualDatasets` 一致的接口：
  - `task_num`
  - `cls_map`
  - `dataloaders`
  - `get_loader(task_idx)`
- 对内改成“每个 task 对应一个 torchvision dataset”。
- 通过 `label_offset` 把各数据集内部的局部标签拼接成一个全局标签空间，保证训练器无需大改。

### 7.2 Backbone 与 CLIP 兼容层

| 文件 | 当前改造 | 作用 |
| :--- | :--- | :--- |
| `core/model/backbone/transformer.py` | 新增 `QuickGELU`、`LoRALinear`、`Mlp_LoRA`、`ResidualAttentionBlock_MLP_LoRA`、`OriginalResidualAttentionBlock`、`OriginalTransformer`、`OriginalVisualTransformer`。 | 对齐 ConDU 的 LoRA 注入方式与 OpenAI CLIP 原始模块布局。 |
| `core/model/backbone/clip.py` | 新增 `AttentionPool2d_LoRA`、`original_impl` 路径、`freeze_non_lora_params()`、原始与 LibContinual 双路径初始化。 | 支持原版 CLIP 严格对齐、ResNet attention pool LoRA 注入，以及 LoRA-only 训练。 |

#### `clip.py` 中的关键兼容参数

- `original_impl`
  - 为 `True` 时，视觉和文本 Transformer 使用 OpenAI/ConDU 风格原始模块布局。
  - 用于严格对齐原版 checkpoint 与模块命名。
- `block_layer: ResidualAttentionBlock_MLP_LoRA`
  - 表示在 Transformer block 的 MLP 两层上使用 LoRA。
- `lora_rank`
  - 控制 LoRA 低秩分量的秩。
- `act_layer: QuickGELU`
  - 确保与 CLIP 预训练权重的激活函数一致。

### 7.3 调度器与训练预算

| 文件 | 当前改造 | 作用 |
| :--- | :--- | :--- |
| `core/scheduler.py` | 新增 `CosineAnnealingWarmUpConDU`。 | 对齐 ConDU 原始 `cosine_lr()` 的 warmup-cosine 逻辑，避免 warmup 结束时学习率跳变。 |
| `core/trainer.py` | 支持 `task_learning_rates`、`max_iterations`、per-iteration scheduler step。 | 对齐 ConDU 的 iteration-based 训练语义与 per-task learning rate。 |

`CosineAnnealingWarmUpConDU` 与原框架 `CosineAnnealingWarmUp` 的关键差异在于：

- 原框架的余弦阶段直接使用 `last_epoch / T_max`，warmup 结束时余弦曲线并不从 1.0 开始，会产生学习率跳变。
- 当前实现将余弦阶段重参数化为：
  - `e = last_epoch - warmup_length`
  - `es = T_max - warmup_length`
  从而保证 warmup 结束和余弦起点连续。

### 7.4 训练器 `Trainer` 的改造

| 改造点 | 位置 | 作用 |
| :--- | :--- | :--- |
| `_is_condu_method()` / `_uses_condu_full_eval()` / `_uses_iteration_budget()` | `trainer.py` | 显式隔离 ConDU 特有逻辑，避免侵入其他方法。 |
| `_init_dataloader()` 增加 `multi-dataset` 分支 | `trainer.py` | 接入多数据集 dataloader。 |
| `_init_optim()` 支持 `task_learning_rates` | `trainer.py` | 为不同数据集设置不同学习率。 |
| `_init_optim()` 支持 `CosineAnnealingWarmUpConDU` | `trainer.py` | 对齐原版调度器。 |
| `train_loop()` 中调用 `setup_all_tasks()` | `trainer.py` | 为全任务评测和未见任务推理准备元数据。 |
| `train_loop()` 支持 `few_shot_loader` 替换 | `trainer.py` | 将 few-shot 采样与执行解耦。 |
| `train_loop()` / `_train()` 支持 `max_iterations` | `trainer.py` | 将原 epoch-based 训练扩展为 iteration-based。 |
| `_validate_all_tasks()` | `trainer.py` | 实现 ConDU 的 seen+unseen 全任务评测协议。 |
| `_run_seen_agnostic_diagnosis()` / `_run_reconstruction_diagnosis()` | `trainer.py` | 增加 task-agnostic 与 expert 重构诊断输出。 |

#### `Trainer` 的关键设计原则

- 所有 ConDU 特有逻辑都通过门控函数显式隔离。
- 默认 `LibContinual` 方法仍然走原始 epoch-based 训练与普通 `_validate()`。
- 只有 `classifier.name == "ConDU"` 时，才启用：
  - 多数据集全任务评测
  - iteration budget
  - ConDU 指标打印
  - 诊断输出

## 8. 新增参数与配置手册

本节只列出与当前复现密切相关、且对理解代码行为有实际意义的参数。

### 8.1 顶层训练与数据参数

| 参数 | 位置 | 含义 | 当前作用 |
| :--- | :--- | :--- | :--- |
| `dataset: multi-dataset` | 顶层 | 启用多数据集范式。 | 指示 `Trainer` 走 `get_multi_dataset_dataloader()`。 |
| `task_datasets` | 顶层 | 定义每个 task 对应的数据集、类名和模板。 | 决定任务顺序与标签空间组成。 |
| `template_override` | 顶层 | 用统一模板覆盖所有数据集模板。 | 对应原版 `--template`。 |
| `shuffle_tasks` | 顶层 | 是否随机打乱数据集顺序。 | 控制任务顺序；默认关闭以对齐论文协议。 |
| `batch_size` | 顶层 | 训练 batch size。 | 当前对齐 released code 使用 `64`。 |
| `batch_size_eval` | 顶层 | 评测 batch size。 | 一般设为 `128`。 |
| `max_iterations` | 顶层 | 每个任务的总迭代预算。 | 决定 iteration-based 训练长度。 |
| `task_learning_rates` | 顶层 | 每个任务单独学习率。 | 对齐原始 ConDU 各数据集不同学习率。 |

### 8.2 Backbone 参数

| 参数 | 位置 | 含义 | 说明 |
| :--- | :--- | :--- | :--- |
| `backbone.kwargs.act_layer` | `clip/transformer` | 激活函数类型。 | ConDU/CLIP 复现必须使用 `QuickGELU`。 |
| `backbone.kwargs.block_layer` | `transformer` | Transformer block 类型。 | 设为 `ResidualAttentionBlock_MLP_LoRA` 时启用 MLP LoRA。 |
| `backbone.kwargs.lora_rank` | `clip/transformer` | LoRA 秩。 | 同时影响 Transformer MLP LoRA 与 ResNet attention pool LoRA。 |
| `backbone.kwargs.original_impl` | `clip.py` | 是否启用 OpenAI/ConDU 原版模块布局。 | 用于严格对齐原始 CLIP 实现与 checkpoint。 |

### 8.3 `classifier.kwargs` 中的 ConDU 参数

| 参数 | 含义 | 作用位置 |
| :--- | :--- | :--- |
| `few_shot` | 每类保留的 few-shot 样本数。 | `ConDU._build_few_shot_loader()` |
| `label_smoothing` | 交叉熵标签平滑。 | `ConDU.observe()` |
| `logits_num` | task-agnostic 时参与聚合的 expert 数。 | `ConDU._inference_task_agnostic()` |
| `use_rescaler` | 是否在解耦时乘以 `task_rescaler`。 | `ConDU._decouple_delta()` |
| `expert_prototype` | 是否在 raw expert 特征空间中计算 prototype。 | `ConDU.after_task()` / `_inference_task_agnostic()` |
| `eval_mode` | `mixed` / `agnostic` / `both`。 | `Trainer.train_loop()` / `_validate_all_tasks()` |

### 8.4 task-agnostic 聚合参数

| 参数 | 含义 | 作用位置 |
| :--- | :--- | :--- |
| `agnostic_aggregation` | task-agnostic logits 聚合模式。 | `_get_agnostic_aggregation_mode()` / `_aggregate_agnostic_logits()` |
| `agnostic_weight_temperature` | softmax 温度。 | `_get_agnostic_weight_temperature()` |
| `agnostic_pretrained_score` | pretrained 分支的基准分数。 | `_build_sim_scores()` |
| `agnostic_dynamic_topk` | 是否启用动态门控。 | `_apply_dynamic_weight_gate()` |
| `agnostic_keep_mass` | 动态门控中累计保留的目标权重质量。 | `_resolve_agnostic_keep_mass()` |
| `agnostic_min_keep` | 动态门控最少保留模型数。 | `_resolve_agnostic_min_keep()` |
| `agnostic_own_weight_floor` | own expert 最低最终权重。 | `_resolve_agnostic_own_weight_floor()` / `_apply_own_weight_floor()` |
| `agnostic_preserve_own_expert` | 是否强制保留 own expert。 | `_apply_dynamic_weight_gate()` |

需要特别说明：

- `agnostic_keep_mass`、`agnostic_min_keep`、`agnostic_own_weight_floor` 都可以是：
  - 单一标量；
  - 或按任务/数据集名称覆盖的字典。
- 当前实现支持以下覆盖键形式：
  - `0`
  - `"0"`
  - `"task_0"`
  - `"Flowers"`
  - `"flowers"`

### 8.5 诊断参数

| 参数 | 含义 | 作用位置 |
| :--- | :--- | :--- |
| `diagnose_seen_agnostic` | 是否在 agnostic 评测后输出 seen-task 诊断。 | `Trainer._run_seen_agnostic_diagnosis()` |
| `diagnose_seen_tasks` | 诊断哪些已学任务。 | 同上 |
| `diagnose_seen_max_batches` | 诊断时最多采样多少 batch。 | 同上 |
| `diagnose_reconstruction` | 是否输出 raw expert 与 reconstructed expert 对比。 | `Trainer._run_reconstruction_diagnosis()` |
| `diagnose_reconstruction_tasks` | 重构诊断比较哪些任务。 | 同上 |
| `diagnose_reconstruction_max_batches` | 重构诊断最多采样多少 batch。 | 同上 |

这些诊断参数属于“研究辅助参数”，不是 ConDU 正常训练所必需的运行参数。

## 9. 评测协议与 ConDU 指标

### 9.1 三种评测模式

当前实现支持以下三种模式：

1. `mixed`
   - 对于已学任务：使用 task-aware expert。
   - 对于未学任务：使用 task-agnostic 推理。
   - 对应原版 `eval_MTIL_FT.sh` / `eval_MTIL_LoRA.sh` 的语义。
2. `agnostic`
   - 对所有任务都使用 task-agnostic 推理。
   - 对应原版 `eval_agnostic_MTIL_FT.sh` / `eval_agnostic_MTIL_LoRA.sh`。
3. `both`
   - 同一任务训练结束后，连续执行 `mixed` 和 `agnostic` 两种评测。
   - 目的是减少重复训练成本。

### 9.2 `acc_table` 的含义

与原始 `LibContinual` 不同，ConDU 的 `acc_table` 在当前复现中是一个“完整矩阵”：

```text
A[i, j] = 模型在完成第 i 个任务后，对第 j 个数据集的评测准确率
```

由于 `_validate_all_tasks()` 在每个 session 后会评测全部任务，因此：

- `j <= i` 对应已学任务的 seen-task 表现。
- `j > i` 对应尚未学习任务的 transfer / agnostic 表现。

### 9.3 `Average`、`Last`、`Transfer` 的计算

设共有 `T` 个任务，`A[i, j]` 为上述完整准确率表，则：

```text
Last_j     = A[T-1, j]
Average_j  = (1 / T) * sum_{i=0}^{T-1} A[i, j]
Transfer_j = (1 / j) * sum_{i=0}^{j-1} A[i, j],  j > 0
```

整体指标则取各数据集指标的均值：

```text
ConDU Last     = mean_j Last_j
ConDU Average  = mean_j Average_j
ConDU Transfer = mean_{j>0} Transfer_j
```

这里的 `Transfer` 不适用于第一个任务，因此首任务在打印时显示为 `--`。

### 9.4 session 0 的特殊评测

原版 ConDU 在 `session 0` 的 mixed 评测中实际上直接使用预训练模型，而不是一个已经重构出的 task-aware expert。当前实现通过 `inference_pretrained_only()` 保留了这一行为，以便在严格对齐 released code 时不误改评测协议。

## 10. 当前实现与原始 ConDU 仓库的对应关系

| 原始 ConDU 位置 | 当前 LibContinual 位置 | 对应关系 |
| :--- | :--- | :--- |
| `ConDU/src/delta_models.py` | `core/model/ConDU.py` 的 `_compute_delta()`、`_unify_delta_models()`、`_decouple_delta()` | 原版的 `DeltaModel` 和 `unify_delta_models()` 被整合进 `ConDU` 类内部。 |
| `ConDU/src/models/finetune.py` | `ConDU.before_task()`、`observe()`、`after_task()` | 原版 session 训练脚本的主要逻辑被吸收进 trainer+model 的统一生命周期。 |
| `ConDU/src/models/few_shot_finetune.py` | `ConDU._build_few_shot_loader()` + `Trainer` 中 loader 替换 | few-shot 训练不再是独立脚本，而是任务开始前准备、训练时替换 loader。 |
| `ConDU/src/models/evaluation.py` | `Trainer._validate_all_tasks()` + `ConDU.inference*()` | 原版独立评测脚本被集成到训练器中。 |
| `ConDU/clip/model.py` / `clip/model_lora.py` | `core/model/backbone/clip.py` / `transformer.py` | 当前实现兼容原始 CLIP 路径与 LoRA 路径。 |
| `ConDU/scripts/*.sh` | `config/condu.yaml` + `scripts/gen_benchmark_configs.py` + `scripts/run_all_benchmarks.sh` | 原版 shell 组合被转换为配置生成与统一入口。 |

## 11. 当前实现中的关键解释边界

### 11.1 batch size

经作者澄清，论文中 `batch_size = 32` 的表述应视为论文文字错误，released code 的实际设置是 `64`。因此当前复现在严格对齐 released code 时以 `batch_size = 64` 为准。

### 11.2 LoRA 的 `max_iterations`

经作者澄清，标准 LoRA 实验应使用 `max_iterations = 1000`。released code 中 `MTIL_LoRA.sh` 的 `--iterations 1` 应视为脚本错误，而非真实实验预算。

### 11.3 原版 CLIP 对齐的影响范围

当前代码支持 `original_impl=True` 的严格 CLIP 对齐路径，这是出于复现严谨性考虑而保留的兼容层。但根据当前实验结果，原版 CLIP 与 LibContinual 自身 CLIP 实现的差异并不是主要误差来源，其影响相对有限。

### 11.4 task-agnostic benchmark 是本复现中最困难的部分

严格对齐原版 mean-fusion 实现时，task-agnostic benchmark 会出现显著性能崩塌。根据当前诊断结果，主要原因不是指标实现错误，而是：

- 若干 off-task experts 的跨任务输出质量很差。
- 这些 expert 的 logits 往往表现为：
  - margin 低
  - entropy 高
  - 正确类 logit 不突出
- 在均值融合下，它们会稀释 own expert 的有效信号。

因此当前实现引入了：

- `confidence_weighted` 融合
- `temperature = 0.3`
- 动态门控
- own expert 保护机制

这些机制并不是 ConDU 理论主线本身的一部分，但它们是当前复现中成功逼近原版 task-agnostic benchmark 的关键工程扩展。

当前代码还保留了“置信度 + 余弦相似度”联合加权的实现入口，例如 `_aggregate_agnostic_logits()` 中的 `sim_x_confidence` 模式。就方法设计而言，这同样是值得继续实验的方向，因为它有机会同时利用 prototype 相似度与专家输出置信度两类信息；但由于 task-agnostic 多 benchmark 重复实验的算力开销很高，当前版本并未对这一方向做完整系统的结果扫描。

### 11.5 LoRA 结果的剩余差距主要集中在 Flowers

当前 LoRA 路径已经系统核查了：

- LoRA 注入位置
- 冻结策略
- 优化器与学习率范围
- rank 设置

从多组实验结果来看，LoRA 与原版的主要差距并不是全数据集范围的系统性失配，而是高度集中在 `Flowers`。这说明当前问题更可能来自：

- 细粒度数据集对 LoRA 训练轨迹与数值路径的敏感性；
- raw expert 本身在 Flowers 上的适配不稳定；
- unified reconstruction 对这一误差的进一步放大。

因此，当前证据并不支持“LoRA 主实现存在明确结构性错误”这一结论。

## 12. 对后续维护者的建议

1. 若只关心主算法，请先阅读：
   - `ConDU.before_task()`
   - `ConDU.observe()`
   - `ConDU.after_task()`
   - `ConDU._inference_task_agnostic()`
2. 若要修改 task-agnostic 行为，请同步检查：
   - `ConDU._aggregate_agnostic_logits()`
   - `ConDU._apply_dynamic_weight_gate()`
   - `ConDU._apply_own_weight_floor()`
   - `reproduce/condu/scripts/gen_benchmark_configs.py`
3. 若要新增 benchmark，请优先从配置层扩展，而不是直接改训练器主逻辑。
4. 若只想保留最小 ConDU 主线，理论上可以删除诊断函数：
   - `diagnose_seen_agnostic()`
   - `diagnose_reconstruction()`
   - `Trainer._run_seen_agnostic_diagnosis()`
   - `Trainer._run_reconstruction_diagnosis()`
   这些删除不会破坏基础训练与推理功能。
5. 若要继续优化 task-agnostic benchmark，可以优先尝试：
   - 调高 `agnostic_own_weight_floor`
   - 调整 `agnostic_keep_mass`
   - 调整 `agnostic_min_keep`
   - 重新搜索 `agnostic_weight_temperature`
   - 进一步实验 `sim_x_confidence` 或其他“置信度 + 余弦相似度”联合加权方式

## 13. 结语

当前 `LibContinual` 中的 ConDU 复现，不是简单的脚本搬运，而是一次“将原始多脚本、多数据集、文件系统状态传递范式，重构为单训练器、统一对象生命周期、统一配置驱动范式”的系统性移植。其核心贡献不只是把 `ConDU.py` 跑通，更在于：

- 为 `LibContinual` 扩展了多数据集持续学习范式；
- 为 CLIP/LoRA 模型提供了与 ConDU 一致的骨干支持；
- 为原版并不直接暴露的 ConDU 指标与 task-agnostic 行为建立了统一的评测入口；
- 为 task-agnostic 崩塌问题提供了可重复、可诊断、可继续调优的工程基础。

因此，理解这份复现代码的关键，不应只把注意力放在某一个函数上，而应把它视为“算法、框架与实验协议三者共同重构”的结果。
