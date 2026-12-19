# E32 AI-text 检测器对生成式基线的 AUC

生成侧：30 篇 distilgpt2 keyed-sampling 文档（与 E29 同一机制）；自然侧：Principia 1846 英译 412 个 600-词窗口。
检测器：词 1--3 gram TF-IDF + L2 逻辑回归，5 折分层交叉验证。种子 777。

| 量 | 值 |
|---|---|
| AUC | 0.998 |
| accuracy | 0.934 |

