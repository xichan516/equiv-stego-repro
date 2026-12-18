"""Independent implementation of the equivalence-substitution codec.

This module deliberately does not import tds_codec.py. It re-implements the
frame (sync/length/CRC), keyed slot selection, tokenization, substitution and
rebuilding so that the original implementation can be cross-checked against it.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import zipfile
from dataclasses import dataclass
from typing import Sequence

EN_CLASSES: list[tuple[str, ...]] = [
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
    ("one", "1"), ("two", "2"), ("three", "3"), ("four", "4"), ("five", "5"),
    ("six", "6"), ("seven", "7"), ("eight", "8"), ("nine", "9"), ("ten", "10"),
    ("first", "1st"), ("second", "2nd"), ("third", "3rd"),
]

ZH_CLASSES: list[tuple[str, ...]] = [
    ("和", "与"), ("把", "将"), ("只", "仅"), ("都", "均"), ("从", "自"), ("如", "若"),
]

# Orthographic traditional/simplified pairs plus the same-script function pairs
# that occur in the 1695 Guwen Guanzhi edition. All classes are disjoint.
ZH_CLASSES_EXT: list[tuple[str, ...]] = [
    ("和", "與"), ("把", "將"), ("只", "僅"), ("都", "均"), ("從", "自"), ("如", "若"),
    ("為", "为"), ("於", "于"), ("無", "无"), ("萬", "万"), ("國", "国"), ("時", "时"),
    ("見", "见"), ("說", "说"), ("來", "来"), ("對", "对"), ("會", "会"), ("學", "学"),
    ("實", "实"), ("應", "应"), ("開", "开"), ("關", "关"), ("長", "长"), ("書", "书"),
    ("樂", "乐"), ("禮", "礼"), ("義", "义"), ("東", "东"), ("門", "门"), ("問", "问"),
    ("聽", "听"), ("讀", "读"), ("寫", "写"), ("語", "语"), ("發", "发"),
]

DEFAULT_CLASSES = {"en": EN_CLASSES, "zh": ZH_CLASSES}


@dataclass
class Config:
    key: str = "tds-default-key"
    lang: str = "en"
    window: int = 500
    sync_bits: int = 8
    len_bits: int = 16
    crc_bits: int = 8
    base_jitter: int | None = None
    classes: Sequence[Sequence[str]] | None = None

    def resolved_classes(self):
        if self.classes is not None:
            return [tuple(c) for c in self.classes]
        return [tuple(c) for c in DEFAULT_CLASSES[self.lang]]


def prf_int(key: str, label: str, idx: int, mod: int) -> int:
    digest = hmac.new(key.encode(), f"{label}:{idx}".encode(), hashlib.sha256).digest()
    return int.from_bytes(digest[:8], "big") % int(mod)


def sync_word(cfg: Config) -> list[int]:
    return [prf_int(cfg.key, "sync", i, 2) for i in range(cfg.sync_bits)]


def pack(message: str, cfg: Config) -> list[int]:
    data = message.encode("utf-8")
    n = len(data) * 8
    if n >= (1 << cfg.len_bits):
        raise ValueError("payload too long")
    bits = list(sync_word(cfg))
    bits += [(n >> (cfg.len_bits - 1 - i)) & 1 for i in range(cfg.len_bits)]
    bits += [(byte >> (7 - k)) & 1 for byte in data for k in range(8)]
    reg = 0x5A
    for bit in bits:
        reg = ((reg << 1) & 0xFF) | (((reg >> 7) & 1) ^ bit)
    bits += [(reg >> (cfg.crc_bits - 1 - i)) & 1 for i in range(cfg.crc_bits)]
    return bits


def unpack(bits: list[int], cfg: Config):
    need = cfg.sync_bits + cfg.len_bits + cfg.crc_bits
    if len(bits) < need:
        return None, "too-short"
    n = 0
    for bit in bits[cfg.sync_bits:cfg.sync_bits + cfg.len_bits]:
        n = (n << 1) | bit
    if n <= 0 or n % 8 or n // 8 > 4096:
        return None, "bad-length"
    start = cfg.sync_bits + cfg.len_bits
    if start + n + cfg.crc_bits > len(bits):
        return None, "short-payload"
    body = bits[start:start + n]
    reg = 0x5A
    for bit in bits[:start + n]:
        reg = ((reg << 1) & 0xFF) | (((reg >> 7) & 1) ^ bit)
    want = [(reg >> (cfg.crc_bits - 1 - i)) & 1 for i in range(cfg.crc_bits)]
    if want != bits[start + n:start + n + cfg.crc_bits]:
        return None, "crc-fail"
    data = bytes(int("".join(str(x) for x in body[i:i + 8]), 2)
                 for i in range(0, n, 8))
    try:
        return data.decode("utf-8"), "ok"
    except UnicodeDecodeError:
        return None, "bad-utf8"


def epub_text(path: str) -> str:
    with zipfile.ZipFile(path) as archive:
        parts = []
        for name in archive.namelist():
            if not name.lower().endswith((".xhtml", ".html", ".htm")):
                continue
            text = archive.read(name).decode("utf-8", "ignore")
            text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
            text = re.sub(r"<[^>]+>", " ", text)
            parts.append(text.replace("&nbsp;", " ").replace("&amp;", "&"))
    return "\n".join(parts)


def tokenize(body: str, lang: str):
    if lang == "en":
        matches = list(re.finditer(r"[A-Za-z0-9][A-Za-z0-9'’-]*", body))
        return [m.group(0).lower() for m in matches], [(m.start(), m.end()) for m in matches]
    if lang == "zh":
        import jieba
        jieba.setLogLevel(20)
        tokens, offsets = [], []
        for word, start, end in jieba.tokenize(body):
            if re.fullmatch(r"[\u4e00-\u9fff]+", word):
                tokens.append(word)
                offsets.append((start, end))
        return tokens, offsets
    if lang == "ja":
        from janome.tokenizer import Tokenizer
        tokens, offsets = [], []
        cursor = 0
        for token in Tokenizer().tokenize(body):
            surface = token.surface
            if not re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff々〆ヵヶ]", surface):
                continue
            start = body.find(surface, cursor)
            if start == -1:
                continue
            end = start + len(surface)
            tokens.append(surface)
            offsets.append((start, end))
            cursor = end
        return tokens, offsets
    if lang == "ru":
        matches = list(re.finditer(r"[А-Яа-яЁё]+", body))
        return [m.group(0).lower() for m in matches], [(m.start(), m.end()) for m in matches]
    if lang == "fr":
        # 连字符纳入 token：法语复合数词（dix-sept、vingt-deux…）是连写词，
        # 拆开会让数字等价类把 "dix-sept" 错改成 "10-sept"。
        matches = list(re.finditer(r"[A-Za-zÀ-ÿœŒ0-9][A-Za-zÀ-ÿœŒ0-9'’\-]*", body))
        return [m.group(0).lower() for m in matches], [(m.start(), m.end()) for m in matches]
    if lang == "de":
        matches = list(re.finditer(r"[A-Za-zÀ-ÿœŒ0-9][A-Za-zÀ-ÿœŒ0-9'’]*", body))
        return [m.group(0).lower() for m in matches], [(m.start(), m.end()) for m in matches]
    raise ValueError(lang)


def load_corpus(path: str, cfg: Config, skip_ratio: float | None = None):
    body = epub_text(path) if path.lower().endswith(".epub") else open(path, encoding="utf-8").read()
    if cfg.lang == "zh":
        body = "".join(re.findall(r"[\u4e00-\u9fff。，；：！？、]", body))
    tokens, offsets = tokenize(body, cfg.lang)
    if skip_ratio is None:
        skip_ratio = 0.1 if cfg.lang == "en" else 0.125
    lo = int(len(tokens) * skip_ratio)
    return body, tokens[lo:], offsets[lo:]


def class_index(classes: Sequence[Sequence[str]]):
    index = {}
    for cid, forms in enumerate(classes):
        for fid, form in enumerate(forms):
            index.setdefault(form, (cid, fid))
    return index


def match_case(original: str, replacement: str) -> str:
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _base(cfg: Config) -> int:
    jitter = cfg.base_jitter if cfg.base_jitter is not None else max(1, cfg.window // 2)
    return prf_int(cfg.key, "base", 0, jitter)


def slots_for(tokens: Sequence[str], cfg: Config):
    index = class_index(cfg.resolved_classes())
    base = _base(cfg)
    return [i for i, token in enumerate(tokens) if token in index and i >= base]


def rebuild(body, offsets, tokens, stego, first, last):
    out, cursor = [], offsets[first][0]
    for i in range(first, last + 1):
        start, end = offsets[i]
        if tokens[i] != stego[i]:
            out.append(body[cursor:start])
            out.append(match_case(body[start:end], stego[i]))
            cursor = end
    out.append(body[cursor:offsets[last][1]])
    return "".join(out)


def encode(body, tokens, offsets, message, cfg: Config):
    classes = cfg.resolved_classes()
    index = class_index(classes)
    bits = pack(message, cfg)
    base = _base(cfg)
    slots = [i for i, token in enumerate(tokens) if token in index and i >= base]
    if len(bits) > len(slots):
        raise ValueError(f"payload needs {len(bits)} slots, corpus has {len(slots)}")
    use = slots[:len(bits)]
    stego = list(tokens)
    for j, i in enumerate(use):
        cid = index[tokens[i]][0]
        stego[i] = classes[cid][bits[j]]
    span_text = rebuild(body, offsets, tokens, stego, use[0], use[-1])
    full_text = rebuild(body, offsets, tokens, stego, 0, len(tokens) - 1)
    edits = [(i, tokens[i], stego[i]) for i in use if tokens[i] != stego[i]]
    return {
        "text": full_text, "span_text": span_text, "stego_tokens": stego,
        "tokens": tokens, "used": use, "bits": len(bits), "slots": len(slots),
        "edits": edits, "base": base,
        "windows": len({(i - base) // cfg.window for i in use}),
        "span": use[-1] - use[0] + 1,
    }


def read_bits(tokens: Sequence[str], cfg: Config):
    index = class_index(cfg.resolved_classes())
    base = _base(cfg)
    return [index[token][1] for i, token in enumerate(tokens)
            if token in index and i >= base]


def decode_tokens(tokens: Sequence[str], cfg: Config):
    return unpack(read_bits(tokens, cfg), cfg)


def decode_text(text: str, cfg: Config):
    if cfg.lang == "zh":
        text = "".join(re.findall(r"[\u4e00-\u9fff。，；：！？、]", text))
    tokens, _ = tokenize(text, cfg.lang)
    return decode_tokens(tokens, cfg)
