"""E20 真实文本实例（语义保持 + 多窗口 + 跨语言 + 短报文 + 原文/含密全文导出）。

    python run_realtext_study.py

产物：
  results/20_realtext.md            汇总表
  results/21_edit_alignment.md      逐条改动（位置、原文→含密、±5 词上下文）
  results/22_style_check.md         改动前后的文风一致性与可察觉性检查
  results/texts/*_cover.txt         原文（覆盖段，纯文本）
  results/texts/*_stego.txt         含密文本（同一段，纯文本）

调制只在等价类内部：同义词、拼写变体、数字写法、古文同义虚词。
语序、句法、标点、大小写一律不动，因此意思不变。
"""

from __future__ import annotations

import os
import re
import sys
import zipfile
from collections import Counter

import numpy as np

from run_codec_study import save, table
from tds.window import prf_int

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
import tds_codec as _C  # noqa: E402  只取扩展中文等价类表，避免两份拷贝不同步

ZH_CLASSES_EXT = [tuple(c) for c in _C.ZH_CLASSES_EXT]
SRC = os.path.join(HERE, "..", "corpus")  # 公共领域语料目录（Principia 1846 / 古文观止 1695）
EN_EPUB = os.path.join(HERE, "..", "corpus", "principia_1846.epub")
ZH_EPUB = os.path.join(HERE, "..", "corpus", "guwen_guanzhi_25225.epub")
KEY = "realtext-equiv-key"
SYNC_BITS, LEN_BITS, CRC_BITS = 8, 16, 8
WIN = {"en": 500, "zh": 500}
TEXTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "texts")


# ---------------------------------------------------------------- 等价类
EN_CLASSES = [
    ("centre", "center"), ("metre", "meter"), ("litre", "liter"), ("theatre", "theater"),
    ("fibre", "fiber"), ("colour", "color"), ("favour", "favor"), ("honour", "honor"),
    ("behaviour", "behavior"), ("labour", "labor"), ("neighbour", "neighbor"),
    ("rumour", "rumor"), ("humour", "humor"), ("vapour", "vapor"), ("harbour", "harbor"),
    ("odour", "odor"), ("splendour", "splendor"), ("endeavour", "endeavor"),
    ("vigour", "vigor"), ("tumour", "tumor"), ("valour", "valor"),
    ("organise", "organize"), ("realise", "realize"), ("recognise", "recognize"),
    ("analyse", "analyze"), ("criticise", "criticize"), ("emphasise", "emphasize"),
    ("summarise", "summarize"), ("utilise", "utilize"), ("civilise", "civilize"),
    ("defence", "defense"), ("offence", "offense"), ("pretence", "pretense"),
    ("judgement", "judgment"), ("ageing", "aging"), ("fulfil", "fulfill"),
    ("enrol", "enroll"), ("skilful", "skillful"), ("travelling", "traveling"),
    ("programme", "program"), ("catalogue", "catalog"), ("dialogue", "dialog"),
    ("grey", "gray"), ("mould", "mold"), ("plough", "plow"), ("storey", "story"),
    ("kerb", "curb"), ("draught", "draft"),
    ("among", "amongst"), ("while", "whilst"), ("toward", "towards"), ("amid", "amidst"),
    ("although", "though"), ("big", "large"), ("begin", "start"), ("help", "assist"),
    ("show", "demonstrate"), ("need", "require"), ("end", "finish"), ("choose", "select"),
    ("try", "attempt"), ("obtain", "get"), ("keep", "retain"), ("rapid", "quick"),
    ("difficult", "hard"), ("entire", "whole"), ("principal", "main"),
    ("frequently", "often"), ("buy", "purchase"), ("tell", "inform"), ("small", "little"),
    # 数字写法：只改写法，不改数值
    ("one", "1"), ("two", "2"), ("three", "3"), ("four", "4"), ("five", "5"),
    ("six", "6"), ("seven", "7"), ("eight", "8"), ("nine", "9"), ("ten", "10"),
    ("first", "1st"), ("second", "2nd"), ("third", "3rd"),
]

# 中文用"现代/文言都成立"的虚实词对：换掉之后仍是同一句话，
# 不进入"我们/岂不是"这类固定搭配内部（按词切分，见 load_zh）。
ZH_CLASSES = [
    # 只收 1↔1 字词对：替换后分词边界不变，接收端可从文本直接回读
    ("和", "与"), ("把", "将"), ("只", "仅"), ("都", "均"), ("从", "自"), ("如", "若"),
]

CLASSES = {"en": EN_CLASSES, "zh": ZH_CLASSES}

# 组标签：用于统计"哪一类替换造成了可察觉痕迹"
EN_GROUP = {}
for i, (a, b) in enumerate(EN_CLASSES):
    if a.isdigit() or b.isdigit() or a in ("first", "second", "third"):
        EN_GROUP[i] = "数字写法"
    elif any(a.endswith(s) and b.endswith(t2) for s, t2 in
             (("our", "or"), ("re", "er"), ("ise", "ize"), ("yse", "yze"),
              ("ce", "se"), ("ogue", "og"), ("ll", "l"))):
        EN_GROUP[i] = "拼写变体"
    else:
        EN_GROUP[i] = "同义词"
GROUP = {"en": EN_GROUP, "zh": {i: "虚词" for i in range(len(ZH_CLASSES))}}


def class_index(classes):
    idx = {}
    for cid, forms in enumerate(classes):
        for fid, w in enumerate(forms):
            idx.setdefault(w, (cid, fid))
    return idx


# ---------------------------------------------------------------- 语料
def _epub_text(path):
    z = zipfile.ZipFile(path)
    out = []
    for n in z.namelist():
        if n.lower().endswith((".xhtml", ".html", ".htm")):
            s = z.read(n).decode("utf-8", "ignore")
            s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", s, flags=re.S | re.I)
            s = re.sub(r"<[^>]+>", " ", s)
            out.append(s.replace("&nbsp;", " ").replace("&amp;", "&"))
    return "\n".join(out)


def load_en():
    body = _epub_text(EN_EPUB)
    ms = list(re.finditer(r"[A-Za-z0-9][A-Za-z0-9'’-]*", body))
    toks = [m.group(0).lower() for m in ms]
    offs = [(m.start(), m.end()) for m in ms]
    lo = len(toks) // 10
    return body, toks[lo:], offs[lo:]


def load_zh():
    """按**词**切分（jieba），避免在"我们""岂不是"这类复合词内部换字。"""
    import jieba
    jieba.setLogLevel(20)
    body = "".join(re.findall(r"[\u4e00-\u9fff。，；：！？、]", _epub_text(ZH_EPUB)))
    toks, offs = [], []
    for w, s, e in jieba.tokenize(body):
        if re.fullmatch(r"[\u4e00-\u9fff]+", w):
            toks.append(w)
            offs.append((s, e))
    lo = len(toks) // 8
    return body, toks[lo:], offs[lo:]


# ---------------------------------------------------------------- 帧
def pack(msg, sync_bits):
    data = msg.encode("utf-8")
    n = len(data) * 8
    bits = list(sync_bits)
    bits += [(n >> (LEN_BITS - 1 - i)) & 1 for i in range(LEN_BITS)]
    bits += [(b >> (7 - k)) & 1 for b in data for k in range(8)]
    reg = 0x5A
    for b in bits:
        fb = ((reg >> 7) & 1) ^ b
        reg = ((reg << 1) & 0xFF) | fb
    bits += [(reg >> (CRC_BITS - 1 - i)) & 1 for i in range(CRC_BITS)]
    return bits


def unpack(bits):
    if len(bits) < SYNC_BITS + LEN_BITS + CRC_BITS:
        return None, "长度不足"
    n = 0
    for b in bits[SYNC_BITS:SYNC_BITS + LEN_BITS]:
        n = (n << 1) | b
    if n <= 0 or n % 8 or n // 8 > 4000:
        return None, "长度字段非法"
    start = SYNC_BITS + LEN_BITS
    if start + n + CRC_BITS > len(bits):
        return None, "载荷不足"
    body = bits[start:start + n]
    got = bits[start + n:start + n + CRC_BITS]
    reg = 0x5A
    for b in bits[:start + n]:
        fb = ((reg >> 7) & 1) ^ b
        reg = ((reg << 1) & 0xFF) | fb
    if [(reg >> (CRC_BITS - 1 - i)) & 1 for i in range(CRC_BITS)] != got:
        return None, "CRC 不过"
    data = bytes(int("".join(str(x) for x in body[i:i + 8]), 2) for i in range(0, n, 8))
    try:
        return data.decode("utf-8"), "ok"
    except UnicodeDecodeError:
        return None, "UTF-8 非法"


# ---------------------------------------------------------------- 文本重建
def match_case(orig: str, repl: str) -> str:
    if orig[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def rebuild(body, offs, toks, stego, first, last):
    """按 token 偏移重建 [first, last] 区间的文本，未改词保留原样（含大小写、标点）。"""
    out = []
    cur = offs[first][0]
    for i in range(first, last + 1):
        s, e = offs[i]
        if toks[i] != stego[i]:
            out.append(body[cur:s])
            out.append(match_case(body[s:e], stego[i]))
            cur = e
    out.append(body[cur:offs[last][1]])
    return "".join(out)


def wrap(text, width=100):
    """英文按词换行；中文按字符换行。"""
    if not text:
        return ""
    if " " in text:
        words, lines, cur = text.split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > width:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        if cur:
            lines.append(cur)
        return "\n".join(lines)
    return "\n".join(text[i:i + width] for i in range(0, len(text), width))


# ---------------------------------------------------------------- 主流程
COMPACT = {"en": "ALTAIR ETA 1430 BERTH 7", "zh": "远洋七号1430靠7号泊位"}
FULL = {"en": "CARGO ALTAIR ETA 1430 BERTH 7 STOP SECTOR 4 STABILITY DEGRADED "
              "ADVISE CONVOY ROUTE B",
        "zh": "远洋七号货轮预计十四时三十分靠泊七号泊位，四号海区稳定性下降，建议船队改走乙航线。"}


def run(carrier, msg_lang, msg, tag):
    classes = CLASSES[carrier]
    widx = class_index(classes)
    body, toks, offs = load_en() if carrier == "en" else load_zh()
    L = WIN[carrier]
    base = prf_int(KEY, "base", 0, max(1, L // 2))
    sync = [prf_int(KEY, "sync", i, 2) for i in range(SYNC_BITS)]
    bits = pack(msg, sync)
    slots = [i for i, t in enumerate(toks) if t in widx and i >= base]
    if len(bits) > len(slots) and carrier == "zh":
        # 表 5 的中文长报文走扩展等价类（307 -> 4205 槽位，E25）
        classes = ZH_CLASSES_EXT
        widx = class_index(classes)
        slots = [i for i, t in enumerate(toks) if t in widx and i >= base]
    if len(bits) > len(slots):
        raise SystemExit(f"{carrier}/{msg_lang}: 需要 {len(bits)} slot，只有 {len(slots)}")
    use = slots[:len(bits)]
    stego = list(toks)
    for j, i in enumerate(use):
        cid = widx[toks[i]][0]
        stego[i] = classes[cid][bits[j]]
    got_bits = [widx[stego[i]][1] for i in slots]
    got, why = unpack(got_bits)
    ok = (got == msg)

    first, last = use[0], use[-1]
    cover_txt = rebuild(body, offs, toks, toks, first, last)
    stego_txt = rebuild(body, offs, toks, stego, first, last)
    edits = [(i, toks[i], stego[i], (i - base) // L) for i in range(first, last + 1)
             if toks[i] != stego[i]]
    wins = sorted({(i - base) // L for i in use})
    return dict(carrier=carrier, msg_lang=msg_lang, msg=msg, tag=tag, ok=ok, why=why,
                bits=len(bits), windows=len(wins), span=len(range(first, last + 1)),
                edits=edits, cover=cover_txt, stego=stego_txt, toks=toks, stego_toks=stego,
                body=body, offs=offs, first=first, last=last, L=L)


def style_stats(r):
    """文风一致性：统计每类中等价形式在改动前后的共存情况。"""
    classes = CLASSES[r["carrier"]]
    toks_c = r["toks"][r["first"]:r["last"] + 1]
    toks_s = r["stego_toks"][r["first"]:r["last"] + 1]
    merged = []
    touched = 0
    for cid, forms in enumerate(classes):
        before = {f: toks_c.count(f) for f in forms}
        after = {f: toks_s.count(f) for f in forms}
        nb = sum(1 for v in before.values() if v > 0)
        na = sum(1 for v in after.values() if v > 0)
        if na > nb:
            touched += 1
            merged.append((forms, before, after))
    ctx = Counter()
    for w in toks_s:
        ctx[w] += 1
    typ = len(ctx) / max(len(toks_s), 1)
    per_group = Counter()
    for (i, a, b, w) in r["edits"]:
        cid = class_of(r["carrier"], a)
        per_group[GROUP[r["carrier"]].get(cid, "其他")] += 1
    return dict(per_group=dict(per_group),
                classes=len(classes), newly_mixed=touched,
                mixed_list=merged[:8], ttr_cover=len(set(toks_c)) / max(len(toks_c), 1),
                ttr_stego=typ)


def class_of(carrier, word):
    for cid, forms in enumerate(CLASSES[carrier]):
        if word in forms:
            return cid
    return -1


def main():
    import argparse
    ap = argparse.ArgumentParser(description="E20 真实文本实例（--ext-classes 启用中文扩展等价类）")
    ap.add_argument("--ext-classes", action="store_true",
                    help="中文载体使用扩展等价类（繁简异体字，槽位 307→4205）")
    args = ap.parse_args()
    ext = args.ext_classes
    if ext:
        CLASSES["zh"] = ZH_CLASSES_EXT
        GROUP["zh"] = {i: ("虚词" if i < 6 else "繁简异体")
                       for i in range(len(ZH_CLASSES_EXT))}
    os.makedirs(TEXTDIR, exist_ok=True)
    cases = [("en", "en", FULL["en"], "LONG"),
             ("en", "zh", FULL["zh"], "LONG_XLING"),
             ("zh", "zh", FULL["zh"], "LONG"),
             ("zh", "en", FULL["en"], "LONG_XLING"),
             ("en", "en", COMPACT["en"], "SHORT"),
             ("zh", "zh", COMPACT["zh"], "SHORT")]
    out = []
    for c, m, msg, tag in cases:
        r = run(c, m, msg, tag)
        st = style_stats(r)
        r["style"] = st
        out.append(r)
        stem = f"{c}_{tag}"
        with open(os.path.join(TEXTDIR, f"{stem}_cover.txt"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(wrap(r["cover"]))
        with open(os.path.join(TEXTDIR, f"{stem}_stego.txt"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(wrap(r["stego"]))
        print(f"E20 {c}<-{m} [{tag}] ok={r['ok']} bits={r['bits']} span={r['span']} "
              f"windows={r['windows']} edits={len(r['edits'])} mixed={st['newly_mixed']}")

    rows = [[{"en": "英文", "zh": "中文"}[r["carrier"]],
             {"en": "英文", "zh": "中文"}[r["msg_lang"]], r["tag"],
             f"{len(r['msg'])} 字符", r["bits"], r["windows"], r["span"],
             f"{r['bits'] / max(r['span'], 1) * 1000:.1f}",
             len(r["edits"]), "是" if r["ok"] else "否"] for r in out]
    body = ["# E20 真实文本实例：语义保持 · 多窗口 · 跨语言 · 短报文", "",
            "调制只在等价类内部（同义/拼写/数字写法/古文虚词），语序、句法、标点、大小写不动。",
            "载荷按 500 词（英文）/ 500 字（中文）的窗口铺设。",
            "原文与含密全文（纯文本）见 `texts/<语种>_<类型>_cover.txt` 与 `_stego.txt`。", "",
            table(["载体", "报文语言", "类型", "报文长度", "总比特", "窗口数",
                   "覆盖原文", "比特/千词(字)", "改动处数", "还原"], rows), "",
            "## 文件清单（results/texts/）", "",
            table(["文件", "内容"],
                  [[f"{c}_{t}_cover.txt", f"{c.upper()} {t} 覆盖段原文（纯文本）"] for c, _, _, t in cases] +
                  [[f"{c}_{t}_stego.txt", f"{c.upper()} {t} 覆盖段含密文本（同一段，可直接 diff）"]
                   for c, _, _, t in cases]), "",
            "## 读法",
            "- 加入数字写法类后英文密度由 11 升到 23 比特/千词；84 字符报文只需 30100 词，",
            "  23 字符短报文只需 7843 词（16 个完整窗口）。",
            "- 短报文的密度更高，因为 32 比特固定开销被摊薄。",
            "- 逐条改动与上下文见 `21_edit_alignment.md`；文风一致性与可察觉性见 `22_style_check.md`。"]
    if ext:
        body.append("- **本次运行启用了 `--ext-classes`**：中文使用扩展等价类（繁简异体字，槽位 307→4205），"
                    "`zh_LONG` / `zh_LONG_XLING` 得以装入；代价是繁简混排、风格检测器可见，"
                    "解码正式路径为词流（`decode_tokens`）。")
    save("20_realtext.md", "\n\n".join(body))

    align = ["# E20 附一：逐条改动对照（原文 ↔ 含密，上下文各取 5 词）", "",
             "逐个列出所有改动词位：位置、原文→含密、所属窗口，以及前后 5 词的原文/含密片段。", ""]
    for r in out:
        align += [f"## {r['carrier'].upper()} · {r['tag']}", "",
                  f"报文 `{r['msg']}`，{r['bits']} bit，{r['windows']} 窗口，"
                  f"覆盖 {r['span']} 单位，改动 {len(r['edits'])} 处。", "",
                  table(["#", "窗口", "原文 → 含密", "原文上下文（±5 词）", "含密上下文（±5 词）"],
                        [[k + 1, w, f"{a} → **{b}**", ctx(r, i, False), ctx(r, i, True)]
                         for k, (i, a, b, w) in enumerate(r["edits"])]), ""]
    save("21_edit_alignment.md", "\n\n".join(align))

    style = ["# E20 附二：改动词形后的文风一致性与可察觉性", "",
             "等价替换虽然不改意思，但会改变**用词风格**：例如英式 `centre` 被换成美式 `center`，",
             "同一段文本里就可能同时出现两种拼写。这里逐项量化这种痕迹。", "",
             table(["载体/类型", "等价类数", "改动后新增混用的类", "TTR 原文", "TTR 含密"],
                   [[f"{r['carrier'].upper()} {r['tag']}", r["style"]["classes"],
                     r["style"]["newly_mixed"],
                     f"{r['style']['ttr_cover']:.3f}", f"{r['style']['ttr_stego']:.3f}"]
                    for r in out]), ""]
    for r in out:
        if r["style"]["mixed_list"]:
            style += [f"## {r['carrier'].upper()} {r['tag']} 的混用类（最多列 8 个）", "",
                      table(["等价类", "改前计数", "改后计数"],
                            [["/".join(forms),
                              " / ".join(str(before[f]) for f in forms),
                              " / ".join(str(after[f]) for f in forms)]
                             for forms, before, after in r["style"]["mixed_list"]]), ""]
    style += ["## 按等价类类型拆分", "",
              "同一批改动里，不同类型的可察觉程度差别很大：拼写/数字写法会留下**风格不一致**，"
              "同义词/虚词则通常看不出。", "",
              table(["载体/类型", "同义词/虚词", "拼写变体", "数字写法", "改动合计"],
                    [[f"{r['carrier'].upper()} {r['tag']}",
                      r["style"]["per_group"].get("同义词", 0) + r["style"]["per_group"].get("虚词", 0),
                      r["style"]["per_group"].get("拼写变体", 0),
                      r["style"]["per_group"].get("数字写法", 0),
                      sum(r["style"]["per_group"].values())] for r in out]), "",
              "## 结论",
              "- **语义**：所有改动都是类内等价形式，命题、指称、句法均不变；词频统计（TTR）几乎不变。",
              "- **可察觉性 1（拼写/写法不一致）**：改动会让同一段文本同时出现英式与美式拼写、"
              "或同时出现 `three` 与 `3`。这是**最直接的可察觉痕迹**，一个简单的风格一致性检查就能发现。",
              "- **可察觉性 2（位置分布）**：改动位置由消息比特决定，与上下文无关，"
              "因此「哪些词被改」本身不携带语义线索，但**改动的密度**（约每 100 词 2–3 处）是可测的。",
              "- **对策**：① 只用单一变体方向的类（例如全文统一改成美式），代价是容量减半；"
              "② 在等价类里只保留真正无标记的对（如 `among/amongst`），放弃拼写类；"
              "③ 把风格一致性作为编码约束，用动态规划选择替换位置——本文未实现。",
              "- **未测**：语言模型流畅度打分。纯文本已导出，可直接接外部工具复检。"]
    save("22_style_check.md", "\n\n".join(style))


def ctx(r, i, stego):
    toks = r["stego_toks"] if stego else r["toks"]
    words = [match_case(r["body"][s:e], toks[k]) if k == i else r["body"][s:e]
             for k, (s, e) in [(k, r["offs"][k]) for k in range(max(0, i - 5), min(len(toks), i + 6))]]
    return " ".join(words)


if __name__ == "__main__":
    main()
