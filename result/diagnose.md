## 第一行：总览指标                        

 Task 0: own-rank-1=99.91%, own-topk=100.00%, agg=confidence_weighted,                                                                                                                           pretrained=24.30, own-expert=57.46, rank1-expert=57.49,                                                                                                                                             topk-experts=52.33, agnostic=50.71, best-fixed-expert=57.46                                                                                                                         
                                                                                                                                                                                                    
| 指标                  | 含义                                                         |
| --------------------- | ------------------------------------------------------------ |
| **own-rank-1**        | 在prototype排序中，目标任务对应的专家排名第1的样本比例。99.91%表示几乎所有样本都正确将自己的专家排在最高优先级。这衡量的是**排序准确性**。 |
| **own-topk**          | 目标专家出现在top-K选中模型列表中的样本比例。K = `logits_num`（配置中通常为4-5）。100%表示目标专家始终被选入。这衡量的是**召回率**。 |
| **agg**               | 当前使用的聚合模式（mean / similarity_weighted / confidence_weighted / sim_x_confidence）。 |
| **pretrained**        | **仅用预训练模型**（零样本CLIP）推断该任务时的准确率。这是baseline下限。 |
| **own-expert**        | **仅用目标任务自己的专家模型**推断时的准确率。这是该任务的理论上限（= task-aware推断的表现）。 |
| **rank1-expert**      | 对每个样本，**只用prototype排名第1的那个专家**推断的准确率。如果排序完美（own-rank-1=100%），则 rank1-expert ≈ own-expert。 |
| **topk-experts**      | 选出top-K个专家（**不含pretrained**），用当前聚合方式融合它们的logits后的准确率。这隔离了"off-task expert干扰"的影响。 |
| **agnostic**          | 完整的agnostic推断结果：**pretrained + top-K专家**一起参与聚合。这是实际部署时的准确率。 |
| **best-fixed-expert** | 所有专家中，在该任务上准确率最高的那个专家的准确率（不经过任何排序/聚合，直接取最好的）。通常 = own-expert，若不等则说明其他任务的专家在该任务上反而更强。 |

  **诊断逻辑**：通过比较这些探针可定位问题：
  - `own-expert` 高但 `agnostic` 低 → 聚合过程引入了干扰
  - `rank1-expert` ≈ `own-expert` → 排序没问题，问题在聚合
  - `topk-experts` < `own-expert` → off-task专家的logit在拖后腿
  - `agnostic` < `topk-experts` → pretrained模型（零样本）的logit分布有害

---

  ## 第二行：排序分布

  rank1-dist=[T0:99.91%, T1:0.03%, T2:0.03%, T4:0.03%],
  topk-dist=[T0:25.00%, T1:25.00%, T2:24.98%, T7:21.56%]

| 指标           | 含义                                                         |
| -------------- | ------------------------------------------------------------ |
| **rank1-dist** | 各专家被排在第1名的**样本频率分布**。仅展示前4个最频繁的。对Task 0的数据，T0:99.91%表示几乎所有样本正确识别了自己的专家。 |
| **topk-dist**  | 各专家出现在top-K槽位中的**频率分布**（按总槽位数归一化）。如果K=4且有N个样本，分母 = N×K。topk-dist 告诉你哪些off-task专家最频繁地参与了融合，从而可能造成干扰。 |

  **诊断逻辑**：
  - 如果 rank1-dist 中目标专家占比低 → prototype排序失败
  - topk-dist 中占比最高的off-task专家 → 最可能的干扰源

---

  ## 第三行：各专家准确率 & 精度损失链

  expert-accs=[T0:57.46, T3:35.70, T5:31.44, T6:31.35],
  drops(own->topk=5.13, topk->agnostic=1.62, own->agnostic=6.75)

| 指标                    | 含义                                                         |
| ----------------------- | ------------------------------------------------------------ |
| **expert-accs**         | 每个专家单独在该目标任务上的准确率，展示前4高的。T0（自己的专家）57.46%，T3（DTD的专家）在Aircraft上只有35.70%。这揭示了off-task专家的跨任务泛化能力。 |
| **own->topk drop**      | `own-expert` − `topk-experts` = 5.13。纯由off-task专家混入导致的精度下降。 |
| **topk->agnostic drop** | `topk-experts` − `agnostic` = 1.62。额外加入pretrained模型导致的精度下降。 |
| **own->agnostic drop**  | `own-expert` − `agnostic` = 6.75。从理论上限到实际agnostic的**总精度损失**。等于前两者之和。 |

  **诊断逻辑**：
  - own->topk drop 大 → off-task专家干扰严重，需降低其权重或减少K
  - topk->agnostic drop 大 → pretrained模型（零样本）的logit分布有害
  - 两者都大 → 聚合方法整体需要改进

---

  ## 第四行：条件错误率分析

  when-own-correct: pretrained-wrong=68.04%, rank1-wrong=0.00%,
                    topk-wrong=16.45%, agnostic-wrong=21.15%,
                    agnostic-fixes-own-wrong=5.40%

  这一行的分析基础是**own-expert预测正确的那些样本**（也就是理论上应该被正确分类的样本）。

| 指标                         | 含义                                                         |
| ---------------------------- | ------------------------------------------------------------ |
| **pretrained-wrong**         | 在own-expert正确的样本中，pretrained模型预测错误的比例。68.04%说明pretrained的logit方向与正确答案经常不一致。 |
| **rank1-wrong**              | 在own-expert正确的样本中，排名第1的专家预测错误的比例。0%说明排序完美，排名第1的专家和own-expert一致。 |
| **topk-wrong**               | 在own-expert正确的样本中，top-K专家融合后预测错误的比例。16.45%就是说有16.45%的"本该对"的样本被off-task专家带偏了。 |
| **agnostic-wrong**           | 在own-expert正确的样本中，完整agnostic推断预测错误的比例。21.15%进一步比topk-wrong多了约5%，这是pretrained参与带来的额外损害。 |
| **agnostic-fixes-own-wrong** | 在own-expert预测**错误**的样本中，agnostic推断反而预测正确的比例（占全部样本）。5.40%说明聚合偶尔能修正own-expert的错误，但远不够弥补21.15%的损害。 |

  **诊断逻辑**：
  - `agnostic-wrong` 远大于 `agnostic-fixes-own-wrong` → 聚合整体是有害的
  - `topk-wrong` 高 → off-task专家是主要干扰源
  - `pretrained-wrong` 高 → 不应让pretrained参与（或给极低权重）

---

  ## 第五行：logit分布置信度统计

  confidence: pretrained(max=32.30, correct=31.02, margin=0.59, entropy=2.49, wrong-max=32.23),
              own(max=27.88, correct=27.31, margin=1.33, entropy=3.81, wrong-max=27.54)

  这里为每个模型（pretrained是index 0，各专家是index t+1）计算了logit层面的统计量，在所有样本上取均值。

| 指标                                                         | 含义                                                         |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| **max**                                                      | 所有样本上，logit最大值的均值。反映模型对预测的"绝对自信程度"。 |
| **correct**                                                  | 所有样本上，**正确类别**对应logit值的均值。如果 correct ≈ max → 模型通常对正确答案最自信。如果 correct << max → 模型经常自信地预测错误类别。 |
| **margin**                                                   | top-1 logit 减去 top-2 logit 的均值。margin 越大，模型对自己预测越有把握。**这就是 confidence_weighted |
| 融合中的权重信号**。own-expert的margin=1.33远大于pretrained的0.59，所以confidence_weighted能给own-expert更高权重。 |                                                              |
| **entropy**                                                  | logit经过softmax后的熵的均值。熵越低 → 预测越集中/确定。熵越高 → 预测越分散/不确定。注意entropy和margin度量的是不同方面：margin只看top2差距，entropy看整体分布。 |
| **wrong-max**                                                | **仅在模型预测错误的样本上**，logit最大值的均值。如果 wrong-max ≈ max → 模型预测错误时也非常自信（这是危险的，意味着confidence_weighted无法通过margin区分对错）。 |

  **诊断逻辑**：
  - `max - correct` 大 → 模型经常自信地预测错误类别
  - `margin` 高 → 该模型的预测可靠性高，适合在加权融合中获得高权重
  - `wrong-max ≈ max` → 模型犯错时同样自信，confidence filtering 对它不太有效
  - off-task专家的 margin 低 → confidence_weighted 能有效压低其权重

---

  ## 第六行：图像/文本编码器拆解

  own-split: imgExp+txtPre=37.14, imgPre+txtExp=17.58

| 指标              | 含义                                                         |
| ----------------- | ------------------------------------------------------------ |
| **imgExp+txtPre** | 用**专家的image encoder** + **预训练的text encoder**（零样本分类头）的准确率。衡量image encoder的微调质量——即使不用微调后的text encoder，纯靠image feature改善能达到多少。 |
| **imgPre+txtExp** | 用**预训练的image encoder** + **专家的text encoder**（微调后的分类头）的准确率。衡量text encoder的微调质量。 |

  **诊断逻辑**：
  - 如果 `imgExp+txtPre` >> `imgPre+txtExp` → image encoder的微调贡献大，text encoder改善有限
  - 如果两者之和远低于 `own-expert`（整体准确率）→ 两个encoder之间有协同效应，必须配套使用
  - 对于off-task专家，这个拆解可以帮助理解跨任务时哪个encoder的泛化更好

---

  ## 第七行：top off-task 专家详情

  top-offtask=[T1(topk=25.00%, acc=24.12, imgExp+txtPre=24.12, imgPre+txtExp=21.99,
                 max=30.36, correct=29.66, margin=0.40, entropy=3.77, wrong-max=30.36); ...]

  这一行对参与top-K融合中出现频率最高的off-task专家（按topk出现率和准确率排序），展示其完整的详细指标：

| 指标                                     | 含义                                                         |
| ---------------------------------------- | ------------------------------------------------------------ |
| **topk**                                 | 该off-task专家在top-K槽位中的出现频率                        |
| **acc**                                  | 该专家在目标任务上的准确率                                   |
| **imgExp+txtPre**                        | 该专家的image encoder + 预训练text encoder                   |
| **imgPre+txtExp**                        | 预训练image encoder + 该专家的text encoder                   |
| **max/correct/margin/entropy/wrong-max** | 同第五行的logit统计，但针对这个off-task专家在目标任务上的表现 |

  **诊断逻辑**：
  - `margin` 低（如0.40）→ 该off-task专家在目标任务上不确定，confidence_weighted能有效压低它
  - `wrong-max` 高 → 即使预测错误也很自信，会强力干扰融合结果
  - `acc` 远低于 own-expert → 这个专家的logit方向性本身就是有害的

## 新增指标

- weights: ...
  含义是完整 agnostic 融合里，平均有多少权重分给了 pretrained / own expert / all off-task experts，并且还会单独打印
  “在 own expert 本来判对、但 agnostic 最后判错的那些样本上”，这三者的权重分布。
- weights-experts: ...
  含义是只看 top-k experts 融合时，own expert 和 off-task experts 的权重怎么分；这能把 pretrained 的影响和 expert 间互相伤害分开。
- weight-offtask=[...]
  会列出最常拿到高融合权重的几个 off-task expert，并同时给出：
  - 它们的平均融合权重 w
  - 在失败样本上的权重 fail-w
  - experts-only 融合里的权重 ew / ew-fail
  - 以及它们自己的 acc / max / margin / wrong-max

- w: 在完整 agnostic 中平均拿到的权重
- fail-w: 在失败样本里平均拿到的权重
- k: 被保留的频率
- k-fail: 在失败样本里被保留的频率
- ew/ek: 去掉 pretrained 后，expert-only 融合里的对应版本

---

  ## 总结：指标之间的关系

  诊断的核心逻辑是一个**精度损失归因链**：

  own-expert (理论上限)
      ↓ own->topk drop (off-task专家干扰)
  topk-experts
      ↓ topk->agnostic drop (pretrained干扰)
  agnostic (最终表现)

  - 排序层面：`own-rank-1` / `own-topk` 判断prototype排序是否有效
  - 聚合层面：`drops` 量化了各干扰源的影响
  - 条件分析：`when-own-correct` 揭示聚合带来的净损害
  - logit分析：`confidence` 和 `top-offtask` 解释了为什么某些专家的干扰强/弱
  - 编码器拆解：`own-split` 区分了image/text encoder各自的贡献                                                                                                                                                                                  