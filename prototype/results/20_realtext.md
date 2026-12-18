# E20 真实文本实例：语义保持 · 多窗口 · 跨语言 · 短报文



调制只在等价类内部（同义/拼写/数字写法/古文虚词），语序、句法、标点、大小写不动。

载荷按 500 词（英文）/ 500 字（中文）的窗口铺设。

原文与含密全文（纯文本）见 `texts/<语种>_<类型>_cover.txt` 与 `_stego.txt`。



| 载体 | 报文语言 | 类型 | 报文长度 | 总比特 | 窗口数 | 覆盖原文 | 比特/千词(字) | 改动处数 | 还原 |
|---|---|---|---|---|---|---|---|---|---|
| 英文 | 英文 | LONG | 84 字符 | 704 | 48 | 23846 | 29.5 | 347 | 是 |
| 英文 | 中文 | LONG_XLING | 41 字符 | 1016 | 71 | 35366 | 28.7 | 510 | 是 |
| 中文 | 中文 | LONG | 41 字符 | 1016 | 118 | 58464 | 17.4 | 518 | 是 |
| 中文 | 英文 | LONG_XLING | 84 字符 | 704 | 83 | 41448 | 17.0 | 314 | 是 |
| 英文 | 英文 | SHORT | 23 字符 | 216 | 14 | 6795 | 31.8 | 105 | 是 |
| 中文 | 中文 | SHORT | 13 字符 | 264 | 32 | 15813 | 16.7 | 134 | 是 |



## 文件清单（results/texts/）



| 文件 | 内容 |
|---|---|
| en_LONG_cover.txt | EN LONG 覆盖段原文（纯文本） |
| en_LONG_XLING_cover.txt | EN LONG_XLING 覆盖段原文（纯文本） |
| zh_LONG_cover.txt | ZH LONG 覆盖段原文（纯文本） |
| zh_LONG_XLING_cover.txt | ZH LONG_XLING 覆盖段原文（纯文本） |
| en_SHORT_cover.txt | EN SHORT 覆盖段原文（纯文本） |
| zh_SHORT_cover.txt | ZH SHORT 覆盖段原文（纯文本） |
| en_LONG_stego.txt | EN LONG 覆盖段含密文本（同一段，可直接 diff） |
| en_LONG_XLING_stego.txt | EN LONG_XLING 覆盖段含密文本（同一段，可直接 diff） |
| zh_LONG_stego.txt | ZH LONG 覆盖段含密文本（同一段，可直接 diff） |
| zh_LONG_XLING_stego.txt | ZH LONG_XLING 覆盖段含密文本（同一段，可直接 diff） |
| en_SHORT_stego.txt | EN SHORT 覆盖段含密文本（同一段，可直接 diff） |
| zh_SHORT_stego.txt | ZH SHORT 覆盖段含密文本（同一段，可直接 diff） |



## 读法

- 加入数字写法类后英文密度由 11 升到 23 比特/千词；84 字符报文只需 30100 词，

  23 字符短报文只需 7843 词（16 个完整窗口）。

- 短报文的密度更高，因为 32 比特固定开销被摊薄。

- 逐条改动与上下文见 `21_edit_alignment.md`；文风一致性与可察觉性见 `22_style_check.md`。
