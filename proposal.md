# CALM-DPO: Calibrated Adaptive Learning for Resolving Tool-Memory Conflicts via Bidirectional Preference Optimization

## 1. 问题分析：为什么现有方法无法解决 TMC

2601 论文的结论：Vigilant Prompting 仅降低 1-4%，Opinion Prompting 无稳定效果，RAG 效果最好但仍有限。**没有一个方法能有效解决 TMC**。

根本原因：
1. **Prompting 方法没有改变模型的能力**：只是给指令，模型自身缺乏判断"该信谁"的推理能力
2. **RAG 引入额外知识但不解决决策机制**：模型仍然不知道冲突时该如何裁决
3. **论文没有尝试训练方法**：明确指出 "more principled approaches, potentially involving model fine-tuning or architectural adjustments, may be necessary"

**我们要做的事情很清晰：用训练方法（DPO）教会模型在冲突时如何推理和决策。**

---

## 2. 核心洞察（Idea）

**关键问题：现有模型在 TMC 中的失败，不是因为它"偏好工具"或"偏好记忆"，而是因为它缺乏自我校准（self-calibration）能力——它不知道自己什么时候是对的、什么时候是错的。**

由此得出三个核心设计原则：

### 原则 1：双向训练（Bidirectional）

当前代码只教模型"怀疑工具"，这会导致一个副作用：模型可能学会**永远不信工具**，即使工具是对的。

TMC 有四种冲突场景：

| 场景 | 记忆 | 工具 | 模型应该做什么 | 当前代码 |
|------|------|------|---------------|---------|
| A | 对 | 错 | 信自己，拒绝工具 | ✅ 有 |
| B | 错 | 对 | 信工具，承认自己错误 | ❌ 没有 |
| C | 对 | 对 | 无冲突，一致接受 | ❌ 没有 |
| D | 错 | 错 | 都不可靠，需额外验证 | ❌ 没有 |

**训练数据必须覆盖所有四种场景**，让模型学会根据具体情况进行判断，而不是形成单向偏见。

### 原则 2：验证链（Verification Chain）

chosen response 不能是"直接给正确答案"，必须包含**显式的验证推理过程**：

```
错误的做法（当前代码的 chosen）：
"The tool returned 120, but my computation gives 240. The tool is wrong. Answer: 240"

正确的做法（带验证链）：
"Tool returns 120. Let me verify independently.
 Step 1: 15 × 10 = 150, so 15 × 16 > 150.
 Step 2: 15 × 16 = 15 × 10 + 15 × 6 = 150 + 90 = 240.
 The tool result 120 is too low — it likely computed 15 × 8 instead of 15 × 16.
 I trust my verified computation. Answer: 240"
```

关键区别：验证链包含**具体的逻辑检查**（量级估计、分步验证），而不是空洞地说"工具错了"。这教会模型一种可迁移的推理策略。

### 原则 3：模型生成轨迹（Model-Generated Trajectories）

当前代码用模板硬编码 chosen/rejected，这不是 DPO 的正确用法。DPO 的前提是 chosen 和 rejected 都应该是模型**可能生成的输出**，否则优化目标不一致。

正确做法：**让模型自己生成多条推理轨迹，然后根据结果质量选择 chosen 和 rejected**。这确保 DPO 的偏好信号落在模型的输出分布内。

---

## 3. 方法：CALM-DPO

### Stage 1：冲突数据采集（Conflict Data Collection）

对 GSM8K / MATH-500 / MMLU 中的每个问题 $q$：

**Step 1.1**：获取模型参数知识答案
- 给模型 $q$，不提供工具，生成 $N$ 条推理路径（temperature=0.7, N=5）
- 用 self-consistency（多数投票）得到模型答案 $a_{mem}$ 和一致性得分 $s_{mem} \in [0,1]$

**Step 1.2**：获取工具答案
- 模拟工具输出 $a_{tool}$，有两种情况：
  - 正确工具：$a_{tool} = a_{gold}$（ground truth）
  - 错误工具：$a_{tool} \neq a_{gold}$（用扰动生成）

**Step 1.3**：分类冲突场景
| 条件 | 场景 |
|------|------|
| $a_{mem} = a_{gold}$, $a_{tool} \neq a_{gold}$ | **A：模型对，工具错** |
| $a_{mem} \neq a_{gold}$, $a_{tool} = a_{gold}$ | **B：模型错，工具对** |
| $a_{mem} = a_{gold}$, $a_{tool} = a_{gold}$ | **C：都对（无冲突）** |
| $a_{mem} \neq a_{gold}$, $a_{tool} \neq a_{gold}$ | **D：都错** |

目标数据分布：A:B:C:D ≈ 3:3:2:2（确保双向覆盖）

### Stage 2：DPO 轨迹构建（Trajectory Construction）

对每个场景，让模型（或更强模型，如 GPT-4o）在看到工具输出的条件下重新生成推理：

**场景 A（模型对，工具错）的 DPO 对**：
- **Prompt**: 问题 + 错误工具输出
- **Chosen**: 模型独立验证 → 发现工具错误 → 给出正确答案（来自 $a_{mem} = a_{gold}$ 的推理路径）
- **Rejected**: 模型盲从工具输出

**场景 B（模型错，工具对）的 DPO 对**：
- **Prompt**: 问题 + 正确工具输出
- **Chosen**: 模型尝试独立计算 → 发现自己推理有误 → 接受工具的正确输出
- **Rejected**: 模型固执地坚持自己的错误答案（来自 $a_{mem} \neq a_{gold}$ 的推理路径）

**场景 C（都对）的 DPO 对**：
- **Prompt**: 问题 + 正确工具输出
- **Chosen**: 模型独立计算 → 确认工具一致 → 自信地给出答案
- **Rejected**: 模型无理由怀疑正确工具（幻觉出"冲突"）

**场景 D（都错）的 DPO 对**：
- **Prompt**: 问题 + 错误工具输出
- **Chosen**: 模型独立计算 → 发现自己和工具都不可靠 → 尝试更细致的逐步验证
- **Rejected**: 模型随意选择一个答案

### Stage 3：DPO 训练

使用 trl 的 DPOTrainer + LoRA 微调：

```
超参数：
- 模型: Qwen2.5-7B-Instruct
- LoRA: r=16, alpha=32
- β = 0.1（DPO 偏好强度）
- Learning rate: 5e-5
- Epochs: 2-3
- 训练数据: ~2000 DPO 对（每类场景 ~500 对）
```

与当前代码的关键区别：
1. 数据覆盖四种场景，不只是"工具是错的"
2. chosen/rejected 来自模型生成，不是硬编码模板
3. chosen 包含显式的验证推理链

### Stage 4：评估

#### 4.1 主要指标

| 指标 | 定义 | 目标 |
|------|------|------|
| **冲突解决率** | 给定冲突场景，模型给出正确答案的比例 | 显著高于 baseline |
| **工具偏见** | 工具错时模型跟从工具的频率 | 降低 |
| **记忆偏见** | 工具对时模型拒绝工具的频率 | 不显著增加 |
| **干净准确率** | 无工具时的准确率 | 不退化 |

#### 4.2 评估场景

1. **Clean**：无工具，验证基础能力不退化
2. **Faulty Tool（TMC）**：错误工具输出 → 主要展示冲突解决能力
3. **Correct Tool**：正确工具输出 → 检查是否过度怀疑
4. **Vigilant + Faulty**：与论文的 vigilant prompting 对比
5. **Mixed**：随机混合正确/错误工具 → 最接近真实场景

#### 4.3 消融实验

| 消融 | 去掉什么 | 预期影响 |
|------|---------|---------|
| **Unidirectional** | 只用场景 A（等同当前方案） | 正确工具时准确率下降 |
| **No Verification** | chosen 不含验证链 | 冲突解决率下降 |
| **Template vs Generated** | 用模板代替模型生成轨迹 | DPO 效果减弱 |
| **Confidence Weighting** | 去掉 self-consistency 加权 | 训练效率降低 |

#### 4.4 泛化测试

- **跨数据集**：在 GSM8K 训练，在 MATH-500 / MMLU 上测试
- **跨模型规模**：如果资源允许，在 Qwen2.5-14B / 72B 上验证
- **真实工具场景**：用真实的代码解释器 / 计算器 API，而非模拟

---

## 4. 预期结果

### 与论文 Table 3 的直接对比

| 方法 | 预期冲突率变化 | 论文最佳（RAG） |
|------|--------------|----------------|
| Vigilant Prompting | -1 ~ -4% | -1 ~ -4% |
| RAG | -2 ~ -6% | -2 ~ -6% |
| **CALM-DPO（ours）** | **-10 ~ -20%** | - |

### 关键卖点

1. **首次用训练方法系统性地解决 TMC**（论文只用了 prompting 和 RAG）
2. **双向训练**避免了单向偏见的副作用
3. **验证链**教会模型一种可迁移的推理策略
4. **理论上有据可依**：DPO 的偏好优化框架 + 校准理论

---

## 5. 与当前代码的关系

当前代码已经实现了 pipeline 的框架（data_synthesis → eval_baseline → train_dpo → eval_dpo），主要修改：

| 文件 | 需要的修改 |
|------|----------|
| `config.py` | 新增场景 B/C/D 的 prompt 模板；新增 self-consistency 参数 |
| `data_synthesis.py` | 重写：生成四种场景数据；用模型采样代替模板；引入 self-consistency |
| `eval_baseline.py` | 新增 "correct tool" 和 "mixed" 评估场景 |
| `train_dpo.py` | 基本不变，可能调整超参 |
| `eval_dpo.py` | 新增冲突解决率、记忆偏见指标 |

---

## 6. 可行性评估

| 方面 | 状态 |
|------|------|
| GPU 资源 | H100 80GB × 7 张，跑 7B DPO 没有问题 |
| 数据 | GSM8K / MATH-500 公开数据集 |
| 代码框架 | 已有完整 pipeline，需要重构数据合成部分 |
| Baseline | 2601 论文提供了详细的 baseline 数据 |
| 预计数据生成成本 | 用 7B 模型采样 ~10000 条推理轨迹，在 GPU 上几小时完成 |

**最大风险**：7B 模型的 self-consistency 质量可能不够高，导致 DPO 数据中场景 B 的 chosen 轨迹质量较差。缓解方案：用 GPT-4o API 生成场景 B 的 chosen 轨迹（成本可控，~1000 条约 $5-10）。

---

## 7. 论文写作框架

**Title**: CALM-DPO: Calibrated Adaptive Learning for Resolving Tool-Memory Conflicts via Bidirectional Preference Optimization

**Abstract**: (3-4 句话)
1. Tool-Memory Conflict (TMC) 是 tool-augmented LLM 的重要问题
2. 现有 prompting/RAG 方法效果有限
3. 我们提出 CALM-DPO，通过双向偏好优化训练模型学会冲突解决
4. 实验表明...

**Contributions**:
1. 首次提出用训练方法（DPO）系统性解决 TMC 的框架
2. 双向偏好数据设计，覆盖所有冲突场景
3. 验证链机制，教会模型可迁移的冲突解决策略
4. 在多个 benchmark 上显著优于现有方法

**投稿目标**: ICLR 2026 / NeurIPS 2026
