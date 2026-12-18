# E25 独立编解码器、攻击测试与中文槽位扩展

独立实现位于 `prototype/tds/independent.py`，不 import `tds_codec.py`；交叉验证仍调用原实现，只用于比对。

## 25.1 独立实现与交叉验证

| 用例 | 语料一致 | 统计一致 | 文本/token 一致 | 独立解码 | 原实现解码 | 独立→原 | 原→独立 |
|---|---|---|---|---|---|---|---|
| en_LONG | True | True | True | True | True | True | True |
| en_SHORT | True | True | True | True | True | True | True |
| zh_LONG_EXT | True | True | True | True | True | True | True |

交叉验证全部通过时，说明独立实现与原实现在同一协议上互通，而不是只重复原实现的结果。

## 25.2 中文槽位扩展

原 6 组单字等价类在 1695 版《古文觀止》上只有 307 个有效槽位。扩展表加入繁体/简体异体字对（與/与、為/为、於/于、無/无、國/国 等），所有类互斥，仍保持 1↔1 字符替换。

| 方案 | 槽位 | 最大载荷 bits | 最大字节 | 报文 | 需要 bits | 状态 | span | 窗口 | edits | token 解码 | 文本解码 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 307 | 275 | 34 | short_zh | 264 | ok | 65452 | 109 | 137 | ok | bad-length |
| base | 307 | 275 | 34 | long_en | 704 | insufficient_slots | 0 | 0 | 0 | skip | skip |
| base | 307 | 275 | 34 | long_zh | 1016 | insufficient_slots | 0 | 0 | 0 | skip | skip |
| extended | 4205 | 4173 | 521 | short_zh | 264 | ok | 4220 | 9 | 135 | ok | bad-length |
| extended | 4205 | 4173 | 521 | long_en | 704 | ok | 12181 | 25 | 277 | ok | short-payload |
| extended | 4205 | 4173 | 521 | long_zh | 1016 | ok | 18890 | 38 | 551 | ok | bad-length |

扩展后 1016 bit 的中文长报文和 704 bit 的中英跨语言报文都能装下；文本解码仍可能因 jieba 重新分词失败，正式路径是 `decode_tokens`。代价是繁简混排，风格检测器会看到明显痕迹。

## 25.3 攻击测试

攻击作用于独立编码后的 stego。删除/替换在英文上是词级文本操作，在中文上是 token 级操作；`rewrite` 是随机词替换，作为自由改写的代理。`_all` 作用于所有词，`_content` 只作用于非等价类词，`_class` 只作用于承载比特的等价类词。每行 5 个随机种子，`success_rate` 是整条消息还原比例，`mean_ber` 是帧比特错误率。

| 用例 | 攻击 | 比例 | 成功 | BER | 常见原因 |
|---|---|---|---|---|---|
| en_LONG | none | 0% | 1.00 | 0.000 | ok |
| en_LONG | delete_all | 5% | 0.00 | 0.425 | crc-fail |
| en_LONG | delete_all | 10% | 0.00 | 0.453 | crc-fail |
| en_LONG | delete_all | 20% | 0.00 | 0.436 | bad-length |
| en_LONG | delete_all | 30% | 0.00 | 0.443 | bad-length |
| en_LONG | delete_content | 5% | 1.00 | 0.000 | ok |
| en_LONG | delete_content | 10% | 1.00 | 0.000 | ok |
| en_LONG | delete_content | 20% | 0.40 | 0.328 | crc-fail |
| en_LONG | delete_content | 30% | 0.00 | 0.547 | crc-fail |
| en_LONG | delete_class | 1% | 0.00 | 0.416 | crc-fail |
| en_LONG | delete_class | 5% | 0.00 | 0.436 | crc-fail |
| en_LONG | delete_class | 10% | 0.00 | 0.434 | bad-length |
| en_LONG | rewrite_all | 5% | 0.00 | 0.422 | crc-fail |
| en_LONG | rewrite_all | 10% | 0.00 | 0.445 | crc-fail |
| en_LONG | rewrite_all | 20% | 0.00 | 0.450 | bad-length |
| en_LONG | rewrite_all | 30% | 0.00 | 0.439 | bad-length |
| en_LONG | rewrite_content | 5% | 1.00 | 0.000 | ok |
| en_LONG | rewrite_content | 10% | 1.00 | 0.000 | ok |
| en_LONG | rewrite_content | 20% | 1.00 | 0.000 | ok |
| en_LONG | rewrite_content | 30% | 1.00 | 0.000 | ok |
| en_LONG | rewrite_class | 1% | 0.00 | 0.416 | crc-fail |
| en_LONG | rewrite_class | 5% | 0.00 | 0.436 | crc-fail |
| en_LONG | rewrite_class | 10% | 0.00 | 0.434 | bad-length |
| en_LONG | style_normalize | 25% | 0.00 | 0.086 | crc-fail |
| en_LONG | style_normalize | 50% | 0.00 | 0.173 | crc-fail |
| en_LONG | style_normalize | 100% | 0.00 | 0.347 | bad-length |
| en_SHORT | none | 0% | 1.00 | 0.000 | ok |
| en_SHORT | delete_all | 5% | 0.00 | 0.381 | crc-fail |
| en_SHORT | delete_all | 10% | 0.00 | 0.418 | crc-fail |
| en_SHORT | delete_all | 20% | 0.00 | 0.431 | bad-length |
| en_SHORT | delete_all | 30% | 0.00 | 0.431 | bad-length |
| en_SHORT | delete_content | 5% | 1.00 | 0.000 | ok |
| en_SHORT | delete_content | 10% | 1.00 | 0.000 | ok |
| en_SHORT | delete_content | 20% | 0.40 | 0.294 | crc-fail |
| en_SHORT | delete_content | 30% | 0.00 | 0.491 | crc-fail |
| en_SHORT | delete_class | 1% | 0.00 | 0.308 | crc-fail |
| en_SHORT | delete_class | 5% | 0.00 | 0.401 | crc-fail |
| en_SHORT | delete_class | 10% | 0.00 | 0.414 | bad-length |
| en_SHORT | rewrite_all | 5% | 0.00 | 0.365 | bad-length |
| en_SHORT | rewrite_all | 10% | 0.00 | 0.423 | crc-fail |
| en_SHORT | rewrite_all | 20% | 0.00 | 0.441 | bad-length |
| en_SHORT | rewrite_all | 30% | 0.00 | 0.410 | crc-fail |
| en_SHORT | rewrite_content | 5% | 1.00 | 0.000 | ok |
| en_SHORT | rewrite_content | 10% | 1.00 | 0.000 | ok |
| en_SHORT | rewrite_content | 20% | 1.00 | 0.000 | ok |
| en_SHORT | rewrite_content | 30% | 1.00 | 0.000 | ok |
| en_SHORT | rewrite_class | 1% | 0.00 | 0.308 | crc-fail |
| en_SHORT | rewrite_class | 5% | 0.00 | 0.401 | crc-fail |
| en_SHORT | rewrite_class | 10% | 0.00 | 0.414 | bad-length |
| en_SHORT | style_normalize | 25% | 0.00 | 0.089 | crc-fail |
| en_SHORT | style_normalize | 50% | 0.00 | 0.176 | crc-fail |
| en_SHORT | style_normalize | 100% | 0.00 | 0.324 | bad-length |
| zh_LONG_EXT | none | 0% | 1.00 | 0.000 | ok |
| zh_LONG_EXT | delete_all | 5% | 0.00 | 0.500 | bad-length |
| zh_LONG_EXT | delete_all | 10% | 0.00 | 0.502 | bad-length |
| zh_LONG_EXT | delete_all | 20% | 0.00 | 0.506 | bad-length |
| zh_LONG_EXT | delete_all | 30% | 0.00 | 0.507 | bad-length |
| zh_LONG_EXT | delete_content | 5% | 0.20 | 0.409 | bad-length |
| zh_LONG_EXT | delete_content | 10% | 0.00 | 0.523 | bad-length |
| zh_LONG_EXT | delete_content | 20% | 0.00 | 0.523 | bad-length |
| zh_LONG_EXT | delete_content | 30% | 0.00 | 0.506 | bad-length |
| zh_LONG_EXT | delete_class | 1% | 0.00 | 0.452 | crc-fail |
| zh_LONG_EXT | delete_class | 5% | 0.00 | 0.492 | bad-length |
| zh_LONG_EXT | delete_class | 10% | 0.00 | 0.485 | bad-length |
| zh_LONG_EXT | rewrite_all | 5% | 0.00 | 0.487 | bad-length |
| zh_LONG_EXT | rewrite_all | 10% | 0.00 | 0.475 | bad-length |
| zh_LONG_EXT | rewrite_all | 20% | 0.00 | 0.492 | bad-length |
| zh_LONG_EXT | rewrite_all | 30% | 0.00 | 0.505 | bad-length |
| zh_LONG_EXT | rewrite_content | 5% | 1.00 | 0.000 | ok |
| zh_LONG_EXT | rewrite_content | 10% | 1.00 | 0.000 | ok |
| zh_LONG_EXT | rewrite_content | 20% | 1.00 | 0.000 | ok |
| zh_LONG_EXT | rewrite_content | 30% | 1.00 | 0.000 | ok |
| zh_LONG_EXT | rewrite_class | 1% | 0.00 | 0.452 | crc-fail |
| zh_LONG_EXT | rewrite_class | 5% | 0.00 | 0.494 | bad-length |
| zh_LONG_EXT | rewrite_class | 10% | 0.00 | 0.490 | bad-length |
| zh_LONG_EXT | style_normalize | 25% | 0.00 | 0.139 | crc-fail |
| zh_LONG_EXT | style_normalize | 50% | 0.00 | 0.273 | crc-fail |
| zh_LONG_EXT | style_normalize | 100% | 0.00 | 0.545 | bad-length |

## 25.4 风格可检测性

| 用例 | span | cover 混用类 | stego 混用类 | cover P95 | FPR | 被判为 stego | edits |
|---|---|---|---|---|---|---|---|
| en_LONG | 22424 | 10 | 26 | 15 | 0.05 | True | 341 |
| en_SHORT | 5981 | 5 | 20 | 9 | 0.02 | True | 101 |
| zh_LONG_EXT | 18890 | 5 | 21 | 6 | 0.0 | True | 551 |

检测规则：统计同一等价类中同时出现两种形式的类数；阈值取同长度自然窗口的 95 分位。该表只是演示性统计，不是完整 AUC 评测。

## 25.5 结论

- 独立编解码器与原实现互通，clean 情况下统计、文本和 token 完全一致。
- **改写非等价类内容词**（token 数不变）时，消息完整还原；**删除内容词**在低比例（英文 5–10%）可还原，比例更高时解码端绝对 `base` 索引左移，会丢掉前几个比特；中文对内容词删除更敏感。
- 一旦删/改等价类词，帧立即失步；风格归一化直接把比特改成常量，即使只归一化 25%，BER 也已明显升高。
- 扩展中文等价类把 307 槽位提升到 4205，长报文可装入并通过 token 解码；代价是繁简混排，风格检测很容易发现。

## 限制

- `rewrite` 是随机词替换，不是真正的语义改写/LLM 复述；它测的是上界性质的破坏。
- 风格检测只用混用类数，不做完整统计检验或 AUC。
- 扩展中文类包含繁简异体字，属于可察觉的书写风格改变；需要更强隐蔽性时应改用同体同义虚词或额外中文语料。
- 没有做插入攻击、截断攻击和主动分布校正对手。

