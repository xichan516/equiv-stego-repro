# code/ — 主代码

一份代码，两个核心入口：`encode()` 与 `decode()`。其余命令都只是几行调用。

```
code/
├── tds_codec.py   ← 主代码：Config / encode / decode / selftest / export / figures / verify
├── cli.py         ← 命令行外壳（每个子命令一行）
├── manifest.json  ← 复现基准（35 个结果文件的 sha256）
└── README.md
```

## 命令

```bash
python code/cli.py selftest                         # 重跑论文表 5 的六组实例
python code/cli.py encode --lang en --message "ALTAIR ETA 1430" -o stego.txt
python code/cli.py decode --lang en --text stego.txt
python code/cli.py decode --lang zh --tokens stego.txt.tokens.json
python code/cli.py export                           # 重建 result/（表、原文/密文、图）
python code/cli.py figures                          # 只重绘三张图
python code/cli.py verify                           # 跑完 E1–E20 并核对 35 个结果文件
```

作为库调用：

```python
from code import tds_codec as C

cfg = C.Config(lang="en", window=500, sync_bits=8, len_bits=16, crc_bits=8)
body, toks, offs = C.load_corpus("book.epub", cfg)
r = C.encode(body, toks, offs, "ALTAIR ETA 1430", cfg)
msg, why = C.decode(r["text"], cfg)          # 中文用 C.decode_tokens(r["stego_tokens"], cfg)
```

## 参数（`Config`）

| 参数 | 默认 | 说明 |
|---|---|---|
| `key` | `tds-default-key` | 决定同步字、起点抖动、窗口铺设 |
| `lang` | `en` | `en`（按词）/ `zh`（按 jieba 词） |
| `channel` | `equiv` | `equiv` 等价替换 / `order` 排列 |
| `ext_classes` | `False` | 中文用扩展等价类（繁简异体字，槽位 307→4205） |
| `window` | 500 | 窗口规模（词/字） |
| `sync_bits` / `len_bits` / `crc_bits` | 8 / 16 / 8 | 帧结构 |
| `classes` | `None` | 自定义等价类；默认用内置中英词表 |
| `order_words` / `head_zone` | 4 / 16 | `order` 通道参数 |
| `base_jitter` | `window//2` | 起点抖动上界 |

## 两种承载方式

* **equiv（默认，真实文本）**：只在等价类内部换词形（同义、拼写、数字写法、通用虚词），
  语序/句法/标点/大小写不动，语义不变。中文按**词**替换，不进入固定搭配。
* **order（合成语料）**：窗口头部若干词的排列，词频完全不变，对直方图零影响。

## 复现

```bash
python code/cli.py verify     # 跑 6 个实验脚本，核对 35 个结果文件（含 12 个纯文本）
```

当前基准：**全部一致**。

## 已知限制

* 中文解码需要与原端一致的分词结果；`encode` 会写出 `*.tokens.json`。
* `order` 通道会打断语序，只用于合成语料的容量演示。
* 等价替换会改变语体（英式/美式拼写、数字写法），可察觉性见 `result/04_原始实验输出/22_style_check.md`。
