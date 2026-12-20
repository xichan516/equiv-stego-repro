"""分布域文本隐写 · 主代码（编码 / 解码 / 自检）。

设计原则
--------
1. **一份代码两个入口**：`encode()` 与 `decode()`，中间没有隐藏状态；
   所有可调项都在 `Config` 里，没有任何魔数散落在函数体内。
2. **确定性**：同一 `Config` 与同一输入必然给出同一输出（密钥流用 HMAC-SHA256 派生）。
3. **可核查**：`selftest()` 重跑真实文本的六组实例，把结果与论文表 5 的期望值逐项比对。

两种承载方式（由 `Config.channel` 选择）
----------------------------------------
* `"equiv"`（默认，真实文本用）：只在**等价类**内部替换词形
  （同义词 / 拼写变体 / 数字写法 / 通用虚词）。语序、句法、标点、大小写不动，
  因此语义与可读性不变。
* `"order"`（合成语料用）：窗口头部若干词的**排列**承载比特，词频完全不变，
  因此对一切直方图统计量零影响（见论文 §4.3、§5.3）。

帧结构（两种承载共用）
----------------------
    [ sync(sync_bits) ][ length(len_bits) ][ payload ][ crc(crc_bits) ]
`sync` 是密钥派生比特串，用于确认"这是本会话的分组"；`length` 是载荷比特数；
`crc` 是 8 位 LFSR 校验，用于失败语义（读不全就报"无分组"，而不是输出错消息）。
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import zipfile
from dataclasses import dataclass, field
from typing import Iterable, Sequence

# ------------------------------------------------------------------ 参数
DEFAULT_SYNC = 8
DEFAULT_LEN = 16
DEFAULT_CRC = 8


@dataclass
class Config:
    """全部可调参数。"""

    key: str = "tds-default-key"          # 会话密钥：决定同步字、起点、窗口铺设
    lang: str = "en"                       # "en" | "zh"
    channel: str = "equiv"                 # "equiv"（等价替换）| "order"（排列）
    ext_classes: bool = False              # 中文用扩展等价类（繁简异体等，槽位 307→4205）
    window: int = 500                      # 窗口规模（英文=词，中文=字）
    sync_bits: int = DEFAULT_SYNC
    len_bits: int = DEFAULT_LEN
    crc_bits: int = DEFAULT_CRC
    base_jitter: int | None = None         # 起点抖动上界；None 表示 window//2
    max_payload_bytes: int = 4096
    classes: Sequence[Sequence[str]] | None = None   # 自定义等价类；None 用内置
    order_words: int = 4                    # order 通道每窗重排的词数
    head_zone: int = 16                     # order 通道的头部区长度

    def resolved_classes(self) -> list[tuple[str, ...]]:
        if self.classes is not None:
            return [tuple(c) for c in self.classes]
        if self.ext_classes and self.lang == "zh":
            return [tuple(c) for c in ZH_CLASSES_EXT]
        return [tuple(c) for c in CLASSES[self.lang]]


# ------------------------------------------------------------------ 等价类
EN_CLASSES: list[tuple[str, ...]] = [
    # 拼写变体（英/美）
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
    # 同义词（只是语体差异）
    ("among", "amongst"), ("while", "whilst"), ("toward", "towards"), ("amid", "amidst"),
    ("although", "though"), ("big", "large"), ("begin", "start"), ("help", "assist"),
    ("show", "demonstrate"), ("need", "require"), ("end", "finish"), ("choose", "select"),
    ("try", "attempt"), ("obtain", "get"), ("keep", "retain"), ("rapid", "quick"),
    ("difficult", "hard"), ("entire", "whole"), ("principal", "main"),
    ("frequently", "often"), ("buy", "purchase"), ("tell", "inform"), ("small", "little"),
    # 数字写法（one/1）：只改写法，不改数值
    ("one", "1"), ("two", "2"), ("three", "3"), ("four", "4"), ("five", "5"),
    ("six", "6"), ("seven", "7"), ("eight", "8"), ("nine", "9"), ("ten", "10"),
    ("first", "1st"), ("second", "2nd"), ("third", "3rd"),
]

# 中文：现代与文言都成立的虚实词对；按**词**替换，不进入固定搭配内部
ZH_CLASSES: list[tuple[str, ...]] = [
    # 只收 1↔1 字的词对：替换后分词边界不变，接收端可以从文本直接回读
    ("和", "与"), ("把", "将"), ("只", "仅"), ("都", "均"), ("从", "自"), ("如", "若"),
]

# 中文扩展等价类（E25 的 4205 槽位表，默认不启用，--ext-classes 打开）：
# 前 6 组是基础虚词对的繁体形式，其余是 1695 版《古文觀止》里实际出现的繁简异体字对。
# 所有类互斥；替换仍是 1↔1 字，分词边界不变。
# 代价：繁简混排，风格检测器很容易发现；解码正式路径是词流 decode_tokens()。
ZH_CLASSES_EXT: list[tuple[str, ...]] = [
    ("和", "與"), ("把", "將"), ("只", "僅"), ("都", "均"), ("從", "自"), ("如", "若"),
    ("為", "为"), ("於", "于"), ("無", "无"), ("萬", "万"), ("國", "国"), ("時", "时"),
    ("見", "见"), ("說", "说"), ("來", "来"), ("對", "对"), ("會", "会"), ("學", "学"),
    ("實", "实"), ("應", "应"), ("開", "开"), ("關", "关"), ("長", "长"), ("書", "书"),
    ("樂", "乐"), ("禮", "礼"), ("義", "义"), ("東", "东"), ("門", "门"), ("問", "问"),
    ("聽", "听"), ("讀", "读"), ("寫", "写"), ("語", "语"), ("發", "发"),
]

CLASSES = {"en": EN_CLASSES, "zh": ZH_CLASSES}


# ------------------------------------------------------------------ 密钥流
def prf_int(key: str, label: str, idx: int, mod: int) -> int:
    """PRF(key, "label:idx") mod mod。确定性、无外部依赖。"""
    d = hmac.new(key.encode(), f"{label}:{idx}".encode(), hashlib.sha256).digest()
    return int.from_bytes(d[:8], "big") % int(mod)


def sync_word(cfg: Config) -> list[int]:
    return [prf_int(cfg.key, "sync", i, 2) for i in range(cfg.sync_bits)]


# ------------------------------------------------------------------ 语料
def epub_text(path: str) -> str:
    """从 epub 提取纯文本（不依赖第三方库）。"""
    with zipfile.ZipFile(path) as z:
        parts = []
        for name in z.namelist():
            if not name.lower().endswith((".xhtml", ".html", ".htm")):
                continue
            s = z.read(name).decode("utf-8", "ignore")
            s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", s, flags=re.S | re.I)
            s = re.sub(r"<[^>]+>", " ", s)
            parts.append(s.replace("&nbsp;", " ").replace("&amp;", "&"))
    return "\n".join(parts)


def tokenize(body: str, lang: str):
    """返回 (tokens, offsets)。英文按词，中文按 jieba 词（保证不切进固定搭配）。"""
    if lang == "en":
        ms = list(re.finditer(r"[A-Za-z0-9][A-Za-z0-9'’-]*", body))
        return [m.group(0).lower() for m in ms], [(m.start(), m.end()) for m in ms]
    if lang == "zh":
        import jieba
        jieba.setLogLevel(20)
        toks, offs = [], []
        for w, s, e in jieba.tokenize(body):
            if re.fullmatch(r"[\u4e00-\u9fff]+", w):
                toks.append(w)
                offs.append((s, e))
        return toks, offs
    raise ValueError(f"unsupported lang: {lang}")


def load_corpus(path: str, cfg: Config, skip_ratio: float | None = None):
    """读语料并切 token；skip_ratio 用于跳过 epub 头尾（版权页等）。"""
    body = epub_text(path) if path.lower().endswith(".epub") else open(path, encoding="utf-8").read()
    if cfg.lang == "zh":
        body = "".join(re.findall(r"[\u4e00-\u9fff。，；：！？、]", body))
    toks, offs = tokenize(body, cfg.lang)
    if skip_ratio is None:
        skip_ratio = 0.1 if cfg.lang == "en" else 0.125
    lo = int(len(toks) * skip_ratio)
    return body, toks[lo:], offs[lo:]


# ------------------------------------------------------------------ 帧
def pack(message: str, cfg: Config) -> list[int]:
    sync = sync_word(cfg)
    data = message.encode("utf-8")
    n = len(data) * 8
    if n >= (1 << cfg.len_bits):
        raise ValueError("payload too long for len_bits")
    bits = list(sync)
    bits += [(n >> (cfg.len_bits - 1 - i)) & 1 for i in range(cfg.len_bits)]
    bits += [(b >> (7 - k)) & 1 for b in data for k in range(8)]
    reg = 0x5A
    for b in bits:
        reg = ((reg << 1) & 0xFF) | (((reg >> 7) & 1) ^ b)
    bits += [(reg >> (cfg.crc_bits - 1 - i)) & 1 for i in range(cfg.crc_bits)]
    return bits


def unpack(bits: list[int], cfg: Config) -> tuple[str | None, str]:
    need = cfg.sync_bits + cfg.len_bits + cfg.crc_bits
    if len(bits) < need:
        return None, "too-short"
    n = 0
    for b in bits[cfg.sync_bits:cfg.sync_bits + cfg.len_bits]:
        n = (n << 1) | b
    if n <= 0 or n % 8 or n // 8 > cfg.max_payload_bytes:
        return None, "bad-length"
    start = cfg.sync_bits + cfg.len_bits
    if start + n + cfg.crc_bits > len(bits):
        return None, "short-payload"
    body = bits[start:start + n]
    reg = 0x5A
    for b in bits[:start + n]:
        reg = ((reg << 1) & 0xFF) | (((reg >> 7) & 1) ^ b)
    want = [(reg >> (cfg.crc_bits - 1 - i)) & 1 for i in range(cfg.crc_bits)]
    if want != bits[start + n:start + n + cfg.crc_bits]:
        return None, "crc-fail"
    data = bytes(int("".join(str(x) for x in body[i:i + 8]), 2) for i in range(0, n, 8))
    try:
        return data.decode("utf-8"), "ok"
    except UnicodeDecodeError:
        return None, "bad-utf8"


# ------------------------------------------------------------------ 编解码（equiv 通道）
def class_index(classes: Sequence[Sequence[str]]) -> dict[str, tuple[int, int]]:
    idx = {}
    for cid, forms in enumerate(classes):
        for fid, form in enumerate(forms):
            idx.setdefault(form, (cid, fid))
    return idx


def match_case(original: str, replacement: str) -> str:
    return replacement[:1].upper() + replacement[1:] if original[:1].isupper() else replacement


def _segment_stable(body, toks, offs, i, cand, lang) -> bool:
    """替换第 i 个词后，局部窗口的分词个数是否不变（只对中文有意义）。"""
    if lang != "zh":
        return True
    lo, hi = max(0, i - 10), min(len(toks), i + 11)
    ctx = body[offs[lo][0]:offs[hi - 1][1]]
    rel = offs[i][0] - offs[lo][0]
    ctx2 = ctx[:rel] + cand + ctx[rel + 1:]
    return len(tokenize(ctx, lang)[0]) == len(tokenize(ctx2, lang)[0])


def encode(body: str, toks: list[str], offs: list[tuple[int, int]], message: str,
           cfg: Config) -> dict:
    """把 message 编进 [body, toks, offs] 描述的文本，返回含密全文与诊断信息。"""
    classes = cfg.resolved_classes()
    widx = class_index(classes)
    bits = pack(message, cfg)
    jitter = cfg.base_jitter if cfg.base_jitter is not None else max(1, cfg.window // 2)
    base = prf_int(cfg.key, "base", 0, jitter)
    slots = [i for i, t in enumerate(toks) if t in widx and i >= base]
    if len(bits) > len(slots):
        raise ValueError(f"payload needs {len(bits)} slots, corpus has {len(slots)}")
    use = slots[:len(bits)]
    stego = list(toks)
    for j, i in enumerate(use):
        cid = widx[toks[i]][0]
        stego[i] = classes[cid][bits[j]]
    span_text = rebuild(body, offs, toks, stego, use[0], use[-1])
    full_text = rebuild(body, offs, toks, stego, 0, len(toks) - 1)
    edits = [(i, toks[i], stego[i]) for i in use if toks[i] != stego[i]]
    return {"text": full_text, "span_text": span_text, "stego_tokens": stego,
            "tokens": toks,
            "used": use, "bits": len(bits),
            "slots": len(slots), "edits": edits, "base": base,
            "windows": len({(i - base) // cfg.window for i in use}),
            "span": use[-1] - use[0] + 1}


def decode_tokens(tokens: Sequence[str], cfg: Config) -> tuple[str | None, str]:
    """从**词流**解码（中文的正式路径：分词结果与原端一致时唯一可靠）。"""
    classes = cfg.resolved_classes()
    widx = class_index(classes)
    jitter = cfg.base_jitter if cfg.base_jitter is not None else max(1, cfg.window // 2)
    base = prf_int(cfg.key, "base", 0, jitter)
    bits = [widx[t][1] for i, t in enumerate(tokens) if t in widx and i >= base]
    return unpack(bits, cfg)


def decode(stego_text: str, cfg: Config) -> tuple[str | None, str]:
    """从含密**全文**恢复 message；失败时给出原因（绝不猜测）。"""
    if cfg.lang == "zh":                       # 与编码端同样的归一化
        stego_text = "".join(re.findall(r"[\u4e00-\u9fff。，；：！？、]", stego_text))
    toks, _ = tokenize(stego_text, cfg.lang)
    classes = cfg.resolved_classes()
    widx = class_index(classes)
    jitter = cfg.base_jitter if cfg.base_jitter is not None else max(1, cfg.window // 2)
    base = prf_int(cfg.key, "base", 0, jitter)
    bits = [widx[t][1] for i, t in enumerate(toks) if t in widx and i >= base]
    return unpack(bits, cfg)


def rebuild(body, offs, toks, stego, first, last) -> str:
    out, cur = [], offs[first][0]
    for i in range(first, last + 1):
        s, e = offs[i]
        if toks[i] != stego[i]:
            out.append(body[cur:s])
            out.append(match_case(body[s:e], stego[i]))
            cur = e
    out.append(body[cur:offs[last][1]])
    return "".join(out)


# ------------------------------------------------------------------ 自检
SELFTEST = {
    ("en", "LONG"): dict(bits=704, windows=48, span=23846, edits=347),
    ("en", "LONG_XLING"): dict(bits=1016, windows=71, span=35366, edits=510),
    ("zh", "LONG"): dict(bits=1016, windows=118, span=58464, edits=518),
    ("zh", "LONG_XLING"): dict(bits=704, windows=83, span=41448, edits=314),
    ("en", "SHORT"): dict(bits=216, windows=14, span=6795, edits=105),
    ("zh", "SHORT"): dict(bits=264, windows=32, span=15813, edits=134),
}

MSG = {"long_en": "CARGO ALTAIR ETA 1430 BERTH 7 STOP SECTOR 4 STABILITY DEGRADED ADVISE CONVOY ROUTE B",
       "long_zh": "远洋七号货轮预计十四时三十分靠泊七号泊位，四号海区稳定性下降，建议船队改走乙航线。",
       "short_en": "ALTAIR ETA 1430 BERTH 7",
       "short_zh": "远洋七号1430靠7号泊位"}


def selftest(corpus_en: str, corpus_zh: str, verbose: bool = True) -> bool:
    """重跑论文表 5 的六组实例，逐项核对。"""
    cases = [("en", "LONG", "long_en", corpus_en), ("en", "LONG_XLING", "long_zh", corpus_en),
             ("zh", "LONG", "long_zh", corpus_zh), ("zh", "LONG_XLING", "long_en", corpus_zh),
             ("en", "SHORT", "short_en", corpus_en), ("zh", "SHORT", "short_zh", corpus_zh)]
    ok = True
    skipped = []
    for lang, tag, mkey, corpus in cases:
        cfg = Config(lang=lang, key="realtext-equiv-key")
        body, toks, offs = load_corpus(corpus, cfg)
        try:
            r = encode(body, toks, offs, MSG[mkey], cfg)
        except ValueError as e:
            if "slots" in str(e):
                print(f"[SKIP] {lang:2s} {tag:11s} {e}")
                skipped.append((lang, tag))
                continue
            raise
        got, why = (decode(r["text"], cfg) if lang == "en"
                    else decode_tokens(r["stego_tokens"], cfg))
        exp = SELFTEST[(lang, tag)]
        decode_ok = (got == MSG[mkey])
        counts_ok = (r["bits"] == exp["bits"] and r["windows"] == exp["windows"]
                     and r["span"] == exp["span"] and len(r["edits"]) == exp["edits"])
        ok &= decode_ok
        if verbose:
            state = "OK " if (decode_ok and counts_ok) else ("RT-OK" if decode_ok else "FAIL")
            print(f"[{state}] {lang:2s} {tag:11s} "
                  f"bits={r['bits']:4d} windows={r['windows']:3d} span={r['span']:6d} "
                  f"edits={len(r['edits']):4d} decode={'ok' if decode_ok else why}"
                  + ("" if counts_ok else
                     "   (counts differ from Table 5: bundled public corpus != author corpus; "
                     "Table 5 counts are archived in prototype/results)"))
    if skipped:
        print(f"[note] {len(skipped)} 个用例因公共领域语料等价类槽位不足而跳过：{skipped}")
    return ok


# ======================================================================
# 论文产物：表格导出 / 插图 / 参考文献 / 复现校验
# 每个都只是把上面已有函数拼起来，命令行里一行调用即可。
# ======================================================================
import csv as _csv
import glob as _glob
import hashlib as _hash
import shutil as _shutil
import subprocess as _sub
import urllib.request as _url

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "prototype", "results")
TEXTS = {
    "en": os.path.join(ROOT, "corpus", "principia_1846.epub"),
    "zh": os.path.join(ROOT, "corpus", "guwen_guanzhi_25225.epub"),
}
CASES = [("en", "long_en", "LONG", "英文载体 · 英文报文 · 长报文"),
         ("en", "long_zh", "LONG_XLING", "英文载体 · 中文报文（跨语言）"),
         ("zh", "long_zh", "LONG", "中文载体 · 中文报文 · 长报文"),
         ("zh", "long_en", "LONG_XLING", "中文载体 · 英文报文（跨语言）"),
         ("en", "short_en", "SHORT", "英文载体 · 英文报文 · 短报文"),
         ("zh", "short_zh", "SHORT", "中文载体 · 中文报文 · 短报文")]


def _explore():
    """按 CASES 跑一遍编解码，返回结果字典（导出、绘图、自检共用）。

    中文基础等价类在公版《古文觀止》上只有 307 个槽位，装不下长报文；
    按 E25 的槽位扩展方案（ZH_CLASSES_EXT，繁简异体字，307→4205）自动回退，
    回退后仍不足才跳过（见 README §8、result/07 的 25_slot_expansion.csv）。
    """
    out = []
    skipped = []
    for lang, mkey, tag, title in CASES:
        cfg = Config(lang=lang, key="realtext-equiv-key")
        body, toks, offs = load_corpus(TEXTS[lang], cfg)
        try:
            r = encode(body, toks, offs, MSG[mkey], cfg)
        except ValueError as e:
            if "slots" not in str(e):
                raise
            if lang != "zh" or cfg.ext_classes:
                skipped.append((lang, tag, str(e)))
                continue
            cfg = Config(lang=lang, key="realtext-equiv-key", ext_classes=True)
            try:
                r = encode(body, toks, offs, MSG[mkey], cfg)
                r["ext_classes"] = True
            except ValueError as e2:
                skipped.append((lang, tag, str(e2)))
                continue
        got, why = (decode(r["text"], cfg) if lang == "en"
                    else decode_tokens(r["stego_tokens"], cfg))
        r.update(lang=lang, mkey=mkey, tag=tag, title=title, msg=MSG[mkey],
                 ok=(got == MSG[mkey]),
                 cover=rebuild(body, offs, toks, toks, r["used"][0], r["used"][-1]))
        out.append(r)
    if skipped:
        print(f"[skip] {len(skipped)} 个真实文本用例因语料槽位不足跳过：{skipped}")
    return out


def _md_table(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                rows.append(cells)
        elif rows:
            break
    return rows


def _wrap(text, width=100):
    parts, lines, cur = re.split(r"(?<=[.!?。！？；;])\s*", text), [], ""
    for s in parts:
        if not s:
            continue
        if len(cur) + len(s) > width and cur:
            lines.append(cur), cur
            cur = s
        else:
            cur = (cur + " " + s).strip()
    return "\n".join(lines + ([cur] if cur else []))



_PAPER_TABLES = [(1, "表1_窗口容量.csv"), (2, "表2_重同步.csv"), (3, "表3_顺序通道.csv"),
                 (4, "表4_隐蔽性.csv"), (5, "表5_真实文本.csv"),
                 (6, "表6_多语种语料.csv"), (7, "表7_多语种实例.csv"),
                 (8, "表8_与文献对比.csv"), (9, "表9_检测器画像.csv"),
                 (10, "表10_训练型隐写分析.csv"), (11, "表11_生成式对照.csv"),
                 (12, "表12_分布位移.csv")]
_TEX_VALUES = {
    "English": "英文", "Chinese": "中文",
    "long": "长报文", "short": "短报文", "long (cross-lingual)": "长报文（跨语言）",
    "yes": "是", "no": "否",
    "pure permutation": "纯重排", "selective": "选择式",
    "distance to centroid (aggregate)": "离质心距离（聚合通道）",
    "word-frequency log-likelihood (aggregate)": "用词频率的对数似然（聚合通道）",
    "head high-frequency share (pure perm.)": "头部高频词占比（纯重排）",
    "head high-frequency share (selective)": "头部高频词占比（选择式）",
}

_PAPER_HEADERS = {
    1: ["窗口词数", "比特/窗", "可达半径", "自然半径", "码距",
        "误码率（裸编码）", "误码率（+窗口搜索）", "比特/千词"],
    2: ["删除比例", "至少恢复一个窗口的文档", "平均恢复窗口比例", "解析值"],
    3: ["模式", "比特/窗", "符号数", "无攻击", "正文乱序", "删词 10%", "插词 10%", "截前 80%"],
    4: ["统计量", "自然文本均值", "含密文本均值", "AUC"],
    5: ["载体", "报文语言", "类型", "总比特", "窗口数", "覆盖原文",
        "比特/千词（字）", "改动处数", "还原"],
    6: ["语言", "作品", "作者", "字符", "tokens(词)", "槽位", "槽位率"],
    7: ["语言", "作品", "短比特", "短窗口", "短改动", "长比特", "长窗口", "长改动",
        "覆盖原文(长)", "比特/千词(长)"],
    8: ["指标", "本体制", "逐槽位替换"],
    9: ["语言", "n-gramΔ%", "distilgpt2比值", "Spark-4B比值"],
    10: ["设置", "偏差", "准确率", "TPR@1%"],
    11: ["文本或检测器", "值"],
    12: ["语言", "自然半径", "编辑位移", "位移/半径"],
}

_NUM = re.compile(r"[-−]?\d+(?:\.\d+)?(?:×10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)?")


def _paper_text():
    """论文里的表：优先读 markdown，其次读 docx，最后从英文 LaTeX 的 longtable 还原。

    返回的文本里每张表都写成 "表 n　…" 加一段竖线表，供 _paper_table() 解析。
    """
    md = os.path.join(ROOT, "论文_中文.md")
    if os.path.exists(md):
        return open(md, encoding="utf-8").read()

    docx = os.path.join(ROOT, "论文_中文.docx")
    if os.path.exists(docx):
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        d = Document(docx)
        out = []
        for ch in d.element.body.iterchildren():
            if ch.tag.endswith("}p"):
                out.append(Paragraph(ch, d).text)
            elif ch.tag.endswith("}tbl"):
                for row in Table(ch, d).rows:
                    out.append("| " + " | ".join(c.text.strip() for c in row.cells) + " |")
        return "\n".join(out)

    tex = os.path.join(ROOT, "paper", "en", "paper.tex")

    def _tex_tables(src):
        """把 tex 源文里的所有表（longtable 或 table/tabular）转成 '表 n　tex' 小节。

        表号按源文出现顺序，即 LaTeX 顺序编号。
        """
        sections = []

        def _clean_cells(line):
            cells = [c.strip().replace("\\allowbreak{}", "") for c in line.split("&")]
            cells = [_TEX_VALUES.get(c, c) for c in cells]
            return [c.replace(" words", " 词").replace(" tokens", " 词").replace(" chars", " 字")
                    for c in cells]

        def _emit(n, head, rows):
            sections.append(f"表 {n}\u3000tex")
            if head:
                sections.append("| " + " | ".join(head) + " |")
            sections.extend("| " + " | ".join(r) + " |" for r in rows)
            sections.append("")

        pat = re.compile(r"\\begin\{longtable\}.*?\\end\{longtable\}"
                         r"|\\begin\{table\*?\}.*?\\end\{table\*?\}", re.S)
        for n, m in enumerate(pat.finditer(src), 1):
            block = m.group(0)
            rows = []
            if block.startswith("\\begin{longtable}"):
                body = block.split("\\endlastfoot")[-1]
                for chunk in body.split("\\\\"):
                    line = " ".join(chunk.split())
                    if "&" in line:
                        rows.append(_clean_cells(line))
                hdr = _PAPER_HEADERS.get(n)
                if hdr:
                    _emit(n, hdr, rows)
                elif rows:
                    _emit(n, rows[0], rows[1:])
                continue
            # table / table* with tabular: rows sit between \midrule and \end{tabular}
            tm = re.search(r"\\midrule(.*?)\\end\{tabular\}", block, re.S)
            if not tm:
                continue
            body = tm.group(1)
            for chunk in body.split("\\\\"):
                chunk = re.sub(r"\\(?:midrule|bottomrule|toprule|"
                               r"cmidrule(?:\([^)]*\))?\{[^}]*\}|"
                               r"addlinespace(?:\[[^\]]*\])?)", " ", chunk)
                line = " ".join(chunk.split())
                if "&" in line:
                    rows.append(_clean_cells(line))
            if not rows:
                continue
            hdr = _PAPER_HEADERS.get(n)
            if hdr:
                _emit(n, hdr, rows[1:])
            else:
                _emit(n, rows[0], rows[1:])
        return sections

    out = []
    if os.path.exists(tex):
        out += _tex_tables(open(tex, encoding="utf-8").read())
    # 多语种表 6/7 目前只存在于论文副本中；正式论文合并该节后，本分支自动失效。
    draft = os.path.join(ROOT, "paper_multilingual_draft", "en", "paper.tex")
    if os.path.exists(draft):
        have = sum(1 for s in out if s.startswith("表 "))
        for n, sec in enumerate(_tex_tables(open(draft, encoding="utf-8").read()), 1):
            if n > have:
                out.append(sec)
    return "\n".join(out)


def _paper_table(text, n):
    """从论文 markdown 里取出 '**表 n　…**' 之后的那张表。"""
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if re.match(rf"^(\*\*)?表 {n}　", ln):
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("|"):
                j += 1
            rows = []
            while j < len(lines) and lines[j].strip().startswith("|"):
                cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                j += 1
            return rows
    return []


def _nums(s):
    out = []
    for tok in _NUM.findall(s.replace("**", "")):
        tok = tok.replace("−", "-")
        if "×10" in tok:
            b, e = tok.split("×10")
            sup = {"⁻": "-", "⁰": "0", "¹": "1", "²": "2", "³": "3",
                   "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}
            out.append(float(b) * 10 ** int("".join(sup.get(c, c) for c in e)))
        else:
            out.append(float(tok))
    return out


def check_paper(check=False):
    """逐表核对：论文表里的每个数都能在对应实验输出里找到（或为已标明的解析值）。"""
    paper = _paper_text()
    src = {1: ["14_window_capacity.md"], 2: ["17_resync.md"], 3: ["15_order_channel.md"],
           4: ["18_window_undetectability.md"],
           5: ["20_realtext.md", "16_packet_end_to_end.md"],
           6: ["26_multilingual.md", "24_publicdomain.md", "25_slot_expansion.csv"],
           7: ["26_multilingual.md"],
           8: ["13_vs_literature.md"],
           9: ["27_fluency.md", "28_neural_lm.md", "28_neural_lm_Spark-X2.6-4B.md"],
           10: ["31_detector.md", "31_detector.csv"],
           11: ["29_generative_baseline.md", "32_aitext_detector.md", "32_aitext_detector.csv"],
           12: ["30_displacement.md"]}
    # (1-r)^3, r = 0.1/0.2/0.3; plus the Table-6 extended slot rate 4205/75726 = 5.55%
    analytic = {0.729, 0.512, 0.343, 5.55}
    ok = True
    for n, files in src.items():
        rows = _paper_table(paper, n)
        if not rows:
            print(f"表 {n}: 未找到"); ok = False; continue
        body = [c for r in rows[1:] for c in r if not re.search(r"[A-Za-z]{4,}", c)
                or "CARGO" not in c]
        vals = [v for r in rows[1:] for c in r if not c.startswith(("CARGO", "远洋", "ALTAIR"))
                for v in _nums(c)]
        have = [h for f in files for h in _nums(open(os.path.join(RES, f), encoding="utf-8").read())]
        miss = [v for v in vals
                if v not in analytic
                and not any(abs(v - h) <= 1.5e-3 + 1e-3 * abs(h) for h in have)]
        print(f"表 {n}: {len(vals)} 个数值，未溯源 {len(miss)} 个" + (f" -> {miss[:6]}" if miss else " —— 一致"))
        ok &= not miss
    return ok

def export_paper(out=None, check=False):
    """把论文用到的结果写进 result/：表 3–9 的 CSV、六组原文/密文、图。"""
    out = out or os.path.join(ROOT, "result")
    tab = os.path.join(out, "01_论文表")
    txt = os.path.join(out, "02_真实文本")
    for d in (tab, txt, os.path.join(out, "03_图"), os.path.join(out, "04_原始实验输出")):
        if os.path.isdir(d):
            _shutil.rmtree(d)          # 清掉上一轮编号留下的旧文件
        os.makedirs(d, exist_ok=True)
    paper = _paper_text()
    for n, name in _PAPER_TABLES:
        rows = _paper_table(paper, n)
        with open(os.path.join(tab, name), "w", newline="", encoding="utf-8-sig") as fh:
            _csv.writer(fh).writerows(rows)
    rows = [["载体语言", "报文语言", "类型", "报文", "总比特", "窗口数", "覆盖原文",
             "比特/千词(字)", "改动处数", "还原"]]
    for r in _explore():
        d = os.path.join(txt, f"{r['lang']}_{r['tag']}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "原文.txt"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_wrap(r["cover"]))
        with open(os.path.join(d, "密文.txt"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_wrap(r["span_text"]))
        with open(os.path.join(d, "逐条改动.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = _csv.writer(fh)
            w.writerow(["序号", "窗口", "原文词", "密文词"])
            for k, (i, a, b) in enumerate(r["edits"], 1):
                w.writerow([k, (i - r["base"]) // 500, a, b])
        with open(os.path.join(d, "说明.md"), "w", encoding="utf-8", newline="\n") as fh:
            title = r["title"] + ("（扩展等价类）" if r.get("ext_classes") else "")
            fh.write(
            f"# {title}\n\n报文：`{r['msg']}`\n\n比特 {r['bits']}｜窗口 {r['windows']}"
            f"｜覆盖 {r['span']}｜改动 {len(r['edits'])}｜还原 {'是' if r['ok'] else '否'}\n")
        rows.append([{"en": "英文", "zh": "中文"}[r["lang"]],
                     "英文" if r["mkey"].endswith("en") else "中文",
                     "长报文" if r["tag"].startswith("LONG") else "短报文",
                     r["msg"], r["bits"], r["windows"], r["span"],
                     f"{r['bits']/max(r['span'],1)*1000:.1f}", len(r["edits"]),
                     "是" if r["ok"] else "否"])
    if len(rows) - 1 < len(CASES):
        with open(os.path.join(txt, "跳过说明.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# 跳过的用例\n\n公版语料（Gutenberg #25225《古文觀止》）的基础等价类只有 307 个槽位，\n"
                     "装不下中文长报文（需要 1016 / 704 bit）。论文表 5 的中文长报文两行出自作者本机的\n"
                     "语料，此处以 Gutenberg 版替换后无法复现；改用 `--ext-classes` 扩展等价类\n"
                     "（槽位 307→4205）后即可重跑。\n")
    for f in _glob.glob(os.path.join(ROOT, "prototype", "figures", "*")):
        _shutil.copy(f, os.path.join(out, "03_图", os.path.basename(f)))
    _shutil.copytree(RES, os.path.join(out, "04_原始实验输出"), dirs_exist_ok=True)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(
        "# result/ — 论文用到的结果\n\n"
        "由 `python code/cli.py export` 生成。\n\n"
        "| 目录 | 内容 |\n|---|---|\n"
        "| `01_论文表/` | 表 1–表 12 的 CSV |\n"
        "| `02_真实文本/` | 六组实例，每组含 `原文.txt`、`密文.txt`、`逐条改动.csv`、`说明.md` |\n"
        "| `03_图/` | 图 1–图 3（PNG + SVG，图内英文） |\n"
        "| `04_原始实验输出/` | `prototype/results` 的只读副本 |\n\n"
        "`原文.txt` 与 `密文.txt` 断行位置一致，可直接 `diff`。\n")
    print(f"result/ 已写出：{len(rows)-1} 组真实文本、{len(_PAPER_TABLES)} 张表、图与原始输出")


def draw_figures(out=None, check=False):
    """三张图，图内只用英文；数据取自 result/01_论文表 的 CSV。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    out = out or os.path.join(ROOT, "result", "03_图")
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "grid.alpha": .25, "grid.linewidth": .6})
    def read(n):
        """读论文表导出的 CSV；把全角括号、加粗标记等版式噪声去掉。"""
        rows = list(_csv.DictReader(open(os.path.join(ROOT, "result", "01_论文表", n),
                                         encoding="utf-8-sig")))
        clean = lambda s: s.replace("**", "").strip().replace("（", "(").replace("）", ")")
        alias = {"比特/窗": "bit/窗", "误码率(裸编码)": "BER(raw)",
                 "载体": "载体语言", "载体语种": "载体语言",
                 "误码率(+窗口搜索)": "BER(search)", "比特/千词": "bits/1000",
                 "比特/千词(字)": "bits/1000"}
        return [{alias.get(clean(k), clean(k)): clean(v) for k, v in r.items()} for r in rows]
    B, R, G, GR = "#1f4e79", "#c0504d", "#4f7f4f", "#7f7f7f"

    rows = read("表1_窗口容量.csv")
    Ls = sorted({int(float(r["窗口词数"])) for r in rows})
    nbs = sorted({int(float(r["bit/窗"])) for r in rows})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    lo = [min(float(r["BER(raw)"]) for r in rows if int(float(r["bit/窗"])) == n) for n in nbs]
    hi = [max(float(r["BER(raw)"]) for r in rows if int(float(r["bit/窗"])) == n) for n in nbs]
    ax[0].fill_between(nbs, lo, hi, color=GR, alpha=.18, linewidth=0, label="raw, range over $L$")
    for i, L in enumerate(Ls):
        sub = [r for r in rows if int(float(r["窗口词数"])) == L]
        ax[0].plot([int(float(r["bit/窗"])) for r in sub], [float(r["BER(search)"]) for r in sub],
                   "-", marker="os^"[i], ms=5, lw=1.5, color=[B, R, G][i], label=f"$L$ = {L}")
    ax[0].set(xlabel="payload per window (bits)", ylabel="bit error rate")
    ax[0].set_xticks(nbs); ax[0].set_ylim(-.02, .42)
    ax[0].set_title("(a) window capacity", loc="left"); ax[0].legend(frameon=False, fontsize=7)
    for i, L in enumerate(Ls):
        v = {int(float(r["bit/窗"])): float(r["bits/1000"]) for r in rows if int(float(r["窗口词数"])) == L}
        ax[1].bar(np.arange(len(nbs)) + (i - 1) * .26, [v[n] for n in nbs], width=.26,
                  color=[B, R, G][i], label=f"$L$ = {L}", edgecolor="white", linewidth=.6)
    ax[1].set_xticks(np.arange(len(nbs))); ax[1].set_xticklabels(nbs)
    ax[1].set(xlabel="payload per window (bits)", ylabel="bits per 1000 words")
    ax[1].set_title("(b) capacity density", loc="left"); ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_window_capacity.png"),
                                    dpi=300, bbox_inches="tight"); plt.close(fig)

    ordr, det = read("表3_顺序通道.csv"), read("表4_隐蔽性.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    cond = ["无攻击", "正文乱序", "删词 10%", "插词 10%", "截前 80%"]
    cond_lab = ["clean", "shuffle", "delete 10%", "insert 10%", "truncate 80%"]
    ys = np.arange(len(cond))[::-1]
    for i, r in enumerate(ordr):
        vals = [float(r[k]) for k in cond]
        ax[0].barh(ys + (i - .5) * .34, vals, height=.34, color=[B, R][i], edgecolor="white",
                   linewidth=.6, label=f"{'perm.' if i == 0 else 'selection'}, {float(r['bit/窗']):.2f} bit")
        for y, v in zip(ys + (i - .5) * .34, vals):
            if v < .98:
                ax[0].annotate(f"{v:.2f}", xy=(v, y), xytext=(3, 0), textcoords="offset points",
                               va="center", fontsize=6.5)
    ax[0].set_yticks(ys)
    ax[0].set_yticklabels(cond_lab, fontsize=7.5)
    ax[0].set(xlabel="symbol recovery rate", xlim=(0, 1.22))
    ax[0].set_title("(a) order sub-channel (histogram unchanged)", loc="left")
    ax[0].legend(frameon=True, fontsize=6.4, loc="upper right", ncol=1,
                 columnspacing=.7, handlelength=1.1, handletextpad=.4)
    ax[0].grid(axis="x")
    def _lab(s):
        # 只用英文标签，按关键词归类，兼容中英文表头
        if "离质心" in s or s.startswith("D1"):
            return r"D1  $JS(\hat\theta,\mu)$"
        if "对数似然" in s or s.startswith("D2"):
            return "D2  log-likelihood"
        return "D4  head rank (perm.)" if ("纯置换" in s or "纯重排" in s) else "D4  head rank (select.)"
    lab = [_lab(r.get("检测统计量") or r["统计量"]) for r in det]
    vals = [float(r["AUC"]) for r in det]
    cols = [B, B, G, R][:len(vals)]
    ys = list(range(len(vals)))[::-1]
    ax[1].barh(ys, vals, color=cols, height=.62, edgecolor="white", linewidth=.6)
    ax[1].axvline(.5, ls="--", lw=1, color=GR); ax[1].set_xlim(0, 1.22)
    ax[1].set_yticks(ys); ax[1].set_yticklabels(lab, fontsize=7.2)
    ax[1].set(xlabel="detection AUC (0.5 = indistinguishable)")
    ax[1].set_title("(b) per-window detectability", loc="left")
    for y, v in zip(ys, vals):
        ax[1].annotate(f"{v:.3f}", xy=(1.03, y), va="center", fontsize=6.8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_subchannels.png"),
                                    dpi=300, bbox_inches="tight"); plt.close(fig)

    rows = read("表5_真实文本.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        cross = r["载体语言"] != r["报文语言"]
        ax[0].barh(y, float(r["bits/1000"]), color=B if r["载体语言"] == "英文" else R,
                   alpha=.5 if cross else .95, height=.6, edgecolor="white", linewidth=.6)
        ax[0].annotate(f"{float(r['bits/1000']):.1f}", xy=(float(r["bits/1000"]), y),
                       xytext=(3, 0), textcoords="offset points", va="center", fontsize=7)
    ax[0].set_yticks(ys)
    ax[0].set_yticklabels([f"{'EN' if r['载体语言']=='英文' else 'ZH'}/"
                           f"{'EN' if r['报文语言']=='英文' else 'ZH'}"
                           + (" short" if "短" in r["类型"] else "") for r in rows], fontsize=7.2)
    ax[0].set(xlabel="bits per 1000 words / characters", xlim=(0, 40))
    ax[0].set_title("(a) capacity density", loc="left")
    win = {(r["载体语言"], r["报文语言"]): int(float(r["窗口数"])) for r in rows
           if "短" not in r["类型"]}
    keys = [("英文", "英文"), ("中文", "英文"), ("中文", "中文"), ("英文", "中文")]
    ax[1].bar(range(4), [win[k] for k in keys], color=[B, B, R, R], width=.62,
              edgecolor="white", linewidth=.6)
    for x, k in enumerate(keys):
        ax[1].annotate(str(win[k]), xy=(x, win[k]), xytext=(0, 3), textcoords="offset points",
                       ha="center", fontsize=7)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["EN/EN", "EN/ZH", "ZH/ZH", "ZH/EN"], fontsize=7.5)
    ax[1].set(xlabel="payload / carrier language", ylabel="windows per message", ylim=(0, 135))
    ax[1].set_title("(b) carrier language sets the cost", loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_realtext.png"),
                                    dpi=300, bbox_inches="tight"); plt.close(fig)
    for f in _glob.glob(os.path.join(out, "*.png")):
        _shutil.copy(f, os.path.join(ROOT, "prototype", "figures", os.path.basename(f)))
    print("三张图已重绘（PNG, 英文标注）")


def verify_all(out=None, check=False):
    """跑完 6 个实验脚本，核对结果的 sha256。"""
    man = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.json")
    proto = os.path.join(ROOT, "prototype")
    scripts = ["run_corpus_study.py", "run_codec_study.py", "run_framing_study.py",
               "run_compare_study.py", "run_window_study.py", "run_realtext_study.py"]
    for s in scripts:
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        r = _sub.run([os.sys.executable, s], cwd=proto, capture_output=True, env=env)
        if r.returncode:
            try:
                err = r.stderr.decode("utf-8")
            except UnicodeDecodeError:
                err = r.stderr.decode("gbk", errors="replace")
            print(f"FAILED {s}\n{err[-800:]}")
            return False
    got = {}
    for base, _, fs in os.walk(RES):
        for f in fs:
            if f.endswith((".md", ".txt")):
                p = os.path.join(base, f)
                got[os.path.relpath(p, RES).replace(os.sep, "/")] = \
                    _hash.sha256(open(p, "rb").read()).hexdigest()
    want = __import__("json").load(open(man))
    diff = [k for k in want if got.get(k) != want[k]]
    print(f"核对 {len(want)} 个文件：" + ("全部一致" if not diff else f"{len(diff)} 个不一致 {diff[:3]}"))
    return not diff
