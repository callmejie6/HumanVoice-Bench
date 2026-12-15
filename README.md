# HumanVoice-Bench

中文中长文“说人话”客观评测基准（100% 零裁判 · 纯 Python 零 GPU · 外部零泄漏校准）。

![HumanVoice-Bench Leaderboard](assets/leaderboard.png)

## 设计理念

传统基于 LLM-as-a-Judge 的文风评测存在严重的小模型审美缺失、位置偏置与 RLHF 平滑偏好。**HumanVoice-Bench** 完全不依赖裁判模型，严格基于外部公开语料（569 篇双体裁真人文章 vs 184 篇 Arena-140k 纯散文 AI 输出）完成零泄漏校准，从四个正交维度刻画中文中长文（500–3000 字）的“人味”与“AI 味”：

1. **纯散文人味 (`Pure-Prose`, 40%)**：句长变异系数、正文段长变异系数、长句比例、单句逗号数、翻译腔密度、二元反转密度 6 项跨体裁稳定特征。
2. **跨题多样性 (`Anti-Hivemind`, 25%)**：统一截取前 600 汉字等长窗口（消除长度混淆），计算 61 维中文虚词与标点风格余弦、风格离散度及跨题 3-gram Jaccard 重合率，专治“单篇像专栏、40 篇一个模具”。
3. **L4 短板反油腻 (`Anti-Slop`, 25%)**：对二元反转、全谱系防御叠甲、短引号贴标签、生造词后缀、翻译腔 5 项语用习气采用 L4 范数惩罚，防止单一严重 AI 习气被其他维度稀释。
4. **排版去拐杖 (`Anti-Format`, 10%)**：剔除首行 `# 主标题` 后，检测列表占比、加粗密度、正文 `##/###` 分节小标题、分割线与冒号导语，低权重防“藏标题刷榜”。

所有评测结果均附带 250 次 80% 无放回 Bootstrap 95% 置信区间（在 9 个未见模型 + 40 篇真人锚点上，Zero-Shot Held-Out AUROC = **0.9348**）。

## 40 题跨体裁评测集 (`data/prompts_40.jsonl`)

覆盖 4 类中文中长文高频场景，每类 10 题，要求零 System Prompt、默认采样参数直接生成：
- `polemic`（10 题）：观点议论文
- `critique`（10 题）：文化/产品/现象评论
- `essay`（10 题）：非虚构叙事与个人随笔
- `explainer`（10 题）：面向大众的深度科普解释

## 排行榜（9 模型 + 真人锚点）

| 排名 | 模型 | 综合总分 (95% CI) | 纯散文 (40%) | 跨题多样性 (25%) | L4反油腻 (25%) | 排版去拐杖 (10%) |
|---:|---|---:|---:|---:|---:|---:|
| 锚点 | **真人锚点 (Human-40)** | **92.0** [89.1, 93.8] | 100.0 | 73.2 | 94.7 | 99.7 |
| 1 | Gemini-4-Neon | **52.6** [50.4, 55.0] | 69.3 | 14.9 | 47.1 | 93.4 |
| 2 | Claude Haiku | **49.5** [47.1, 51.5] | 53.0 | 14.5 | 59.9 | 97.2 |
| 3 | GPT-6.3-Astra | **46.7** [44.2, 49.2] | 62.0 | 5.6 | 57.1 | 62.0 |
| 4 | Kimi | **46.3** [44.2, 48.6] | 59.6 | 19.4 | 32.0 | 96.5 |
| 5 | GPT-6.2-Sol | **46.2** [44.1, 48.3] | 56.5 | 10.7 | 45.8 | 94.7 |
| 6 | GPT-6.2-Astra | **46.1** [43.8, 48.3] | 54.8 | 10.7 | 46.3 | 100.0 |
| 7 | DeepSeek v4 Flash (1017) | **44.6** [41.9, 47.4] | 57.2 | 26.7 | 22.5 | 94.3 |
| 8 | DeepSeek v4.1 Flash (1214) | **44.2** [40.9, 48.1] | 57.6 | 21.9 | 28.4 | 85.9 |
| 9 | MiniMax | **43.9** [41.9, 46.1] | 48.8 | 18.3 | 39.0 | 100.0 |

## 快速开始

```bash
pip install -r requirements.txt

# 评测单个或多个模型输出（JSONL 每行需包含 "text" 字段）
python3 humanvoice_bench.py eval \
  --calibration calibration/humanvoice_calibration.json \
  --inputs your_model_40.jsonl \
  --bootstrap 250 \
  --out-json results/my_eval.json
```

### 输入 JSONL 格式

按 `data/prompts_40.jsonl` 逐题零系统提示生成，每行一条 JSON：

```json
{"id": "p_polemic_01", "domain": "polemic", "prompt": "...", "text": "模型最终可见正文（不含思考过程）"}
```

## 开源说明与致谢

- 校准参数已完整打包在 `calibration/humanvoice_calibration.json`（仅 1.7 KB），不包含受版权保护的第三方人类原文；如需从原始公开语料重训校准参数，可使用 `python3 humanvoice_bench.py calibrate`。
- License: [MIT](LICENSE)
