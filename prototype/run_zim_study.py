"""E23: external validation on the public-domain literature ZIM archive.

    python run_zim_study.py [--zim <path>] [--n 30]

Reads the ZIM archive with the minimal reader in tds/zim.py, selects English
works across the length range, runs the real-text equivalence codec, and
writes results/23_zim_realtext.md plus a few cover/stego/edit examples.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import shutil
import statistics
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, HERE)

import tds_codec as C
from run_realtext_study import EN_GROUP
from tds.zim import ZimArchive

RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "23_zim_texts")
KEY = "realtext-equiv-key"
LONG_EN = C.MSG["long_en"]
SHORT_EN = C.MSG["short_en"]
LONG_ZH = C.MSG["long_zh"]
SHORT_ZH = C.MSG["short_zh"]
IDX = C.class_index(C.EN_CLASSES)
EN_GROUPS = {cid: EN_GROUP.get(cid, "同义词") for cid in range(len(C.EN_CLASSES))}


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(out)


def save(name, body):
    with open(os.path.join(RES, name), "w", encoding="utf-8") as fh:
        fh.write(body.rstrip() + "\n")


def load_text(text, lang):
    if lang == "zh":
        body = "".join(re.findall(r"[\u4e00-\u9fff。，；：！？、]", text))
    else:
        body = text
    toks, offs = C.tokenize(body, lang)
    skip = 0.1 if lang == "en" else 0.125
    lo = int(len(toks) * skip)
    return body, toks[lo:], offs[lo:]


def slot_count(toks, cfg):
    widx = C.class_index(cfg.resolved_classes())
    return sum(1 for token in toks if token in widx)


def run_case(text, message, lang, keep=False):
    cfg = C.Config(lang=lang, key=KEY)
    body, toks, offs = load_text(text, lang)
    slots = slot_count(toks, cfg)
    need = len(C.pack(message, cfg))
    if slots < need:
        return {
            "status": "insufficient_slots", "bits": need, "slots": slots,
            "windows": 0, "span": 0, "span_chars": 0, "edits": 0,
            "density": 0.0, "density_chars": 0.0, "edit_density": 0.0,
            "ok": False, "why": "needs %d slots, has %d" % (need, slots),
        }, None
    try:
        result = C.encode(body, toks, offs, message, cfg)
    except ValueError as exc:
        return {
            "status": "error", "bits": need, "slots": slots, "windows": 0,
            "span": 0, "span_chars": 0, "edits": 0, "density": 0.0,
            "density_chars": 0.0, "edit_density": 0.0,
            "ok": False, "why": str(exc),
        }, None
    got, why = (C.decode(result["text"], cfg) if lang == "en"
                else C.decode_tokens(result["stego_tokens"], cfg))
    ok = got == message
    start = offs[result["used"][0]][0]
    end = offs[result["used"][-1]][1]
    span_chars = end - start
    row = {
        "status": "ok" if ok else "mismatch", "bits": result["bits"],
        "slots": slots, "windows": result["windows"], "span": result["span"],
        "span_chars": span_chars, "edits": len(result["edits"]),
        "density": result["bits"] / max(result["span"], 1) * 1000,
        "density_chars": result["bits"] / max(span_chars, 1) * 1000,
        "edit_density": len(result["edits"]) / max(result["span"], 1) * 1000,
        "ok": ok, "why": why,
    }
    payload = (body, offs, result) if keep else None
    return row, payload


def style_counts(result):
    groups = Counter()
    for _, old, _ in result["edits"]:
        cid = IDX.get(old, (None, None))[0]
        if cid is not None:
            groups[EN_GROUPS.get(cid, "同义词")] += 1
    forms = Counter()
    lo, hi = result["used"][0], result["used"][-1] + 1
    for token in result["stego_tokens"][lo:hi]:
        if token in IDX:
            cid, fid = IDX[token]
            forms[(cid, fid)] += 1
    by_class = {}
    for (cid, fid), count in forms.items():
        by_class.setdefault(cid, set()).add(fid)
    mixed = sum(1 for forms_in_class in by_class.values() if len(forms_in_class) > 1)
    return groups, mixed, len(by_class)


def write_example(name, body, offs, result, cfg):
    start = offs[0][0]
    end = offs[-1][1]
    slug = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_")[:60] or "work"
    with open(os.path.join(OUT, slug + "_cover.txt"), "w", encoding="utf-8") as fh:
        fh.write(body[start:end])
    with open(os.path.join(OUT, slug + "_stego.txt"), "w", encoding="utf-8") as fh:
        fh.write(result["text"])
    with open(os.path.join(OUT, slug + "_edits.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["序号", "窗口", "原文词", "密文词"])
        for k, (i, old, new) in enumerate(result["edits"], 1):
            writer.writerow([k, (i - result["base"]) // cfg.window, old, new])
    return slug


def pick_sample(meta, n):
    pool = [m for m in meta if m["lang"] == "en" and m["words"] >= 20000]
    pool.sort(key=lambda m: (m["words"], m["url"]))
    if len(pool) <= n:
        return pool
    indexes = [round(i * (len(pool) - 1) / (n - 1)) for i in range(n)]
    return [pool[i] for i in sorted(set(indexes))]


def summarize(rows, label):
    attempted = [r for r in rows if r["status"] != "insufficient_slots"]
    ok = [r for r in attempted if r["ok"]]
    insufficient = [r for r in rows if r["status"] == "insufficient_slots"]
    if not ok:
        return "%s: no successful transmission (%d attempted, %d insufficient slots)" % (
            label, len(attempted), len(insufficient))
    dens = [r["density"] for r in ok]
    edit_dens = [r["edit_density"] for r in ok]
    return ("%s: %d/%d recovered, median %.1f bits/1000, median %.2f edits/1000, "
            "range %.1f-%.1f bits/1000, %d insufficient slots") % (
        label, len(ok), len(attempted), statistics.median(dens),
        statistics.median(edit_dens), min(dens), max(dens), len(insufficient))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zim", default=None)
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args()

    path = args.zim
    if not path:
        path = os.path.join(ROOT, "公有领域世界文学名著集.zim")
    if not os.path.exists(path):
        hits = glob.glob(os.path.join(ROOT, "*.zim"))
        if not hits:
            raise SystemExit("ZIM file not found")
        path = hits[0]

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    archive = ZimArchive(path)
    meta = archive.scan()
    by_lang = Counter(m["lang"] for m in meta)
    chars = Counter()
    for m in meta:
        chars[m["lang"]] += m["chars"]

    sample = pick_sample(meta, args.n)
    texts = archive.read_texts([m["url"] for m in sample])
    short_rows, long_rows = [], []
    examples = []
    style_acc = Counter()
    mixed_counts = []
    for i, m in enumerate(sample):
        text = texts.get(m["url"], "")
        srow, _ = run_case(text, SHORT_EN, "en")
        srow["name"] = m["title"]
        short_rows.append(srow)
        lrow, _ = run_case(text, LONG_EN, "en")
        lrow["name"] = m["title"]
        long_rows.append(lrow)
        if i in (0, len(sample) // 2, len(sample) - 1):
            srow2, payload = run_case(text, SHORT_EN, "en", keep=True)
            if payload:
                cfg = C.Config(lang="en", key=KEY)
                body, offs, result = payload
                groups, mixed, classes = style_counts(result)
                style_acc.update(groups)
                mixed_counts.append(mixed)
                examples.append((m["title"], write_example(m["title"], body, offs, result, cfg)))
        print("E23 %d/%d %s" % (i + 1, len(sample), m["title"][:50]))

    zh_meta = [m for m in meta if m["lang"] == "zh" and "剧情详解" in m["title"]]
    zh_texts = archive.read_texts([m["url"] for m in zh_meta], verbose=False)
    zh_text = "\n\n".join(zh_texts.get(m["url"], "") for m in zh_meta)
    zh_short, _ = run_case(zh_text, SHORT_ZH, "zh")
    zh_long, _ = run_case(zh_text, LONG_ZH, "zh")

    long_ok = [r for r in long_rows if r["status"] != "insufficient_slots"]
    lines = []
    lines.append("# E23 ZIM 外部语料验证：公有领域世界文学名著集")
    lines.append("")
    lines.append("数据源：`%s`。直接用 `prototype/tds/zim.py` 读取，"
                 "不依赖 libzim；正文按 Project Gutenberg 的 START/END 标记截取。" % os.path.basename(path))
    lines.append("")
    lines.append("## 23.1 语料构成")
    lines.append("")
    rows = [[lang, by_lang[lang], chars[lang]] for lang in sorted(by_lang, key=lambda k: -by_lang[k])]
    lines.append(table(["语言", "HTML 篇数", "字符数"], rows))
    lines.append("")
    lines.append("说明：文件名后缀 `(en)`/`(fr)`/`(de)` 等给出原文语言；"
                 "没有后缀的中文剧情详解按 CJK 比例归为 `zh`。`zh` 的 7 篇中有 6 篇是剧情详解，"
                 "另 1 篇是 `说明.html`，不进入 23.4 的中文实验。")
    lines.append("")
    lines.append("## 23.2 英文抽样（按作品长度分层，固定样本）")
    lines.append("")
    lines.append("样本数 %d，每篇至少 20000 词；短报文 `%s`，长报文 `%s`。" % (
        len(sample), SHORT_EN, LONG_EN))
    lines.append("")
    rows = []
    for i, (m, sr, lr) in enumerate(zip(sample, short_rows, long_rows), 1):
        rows.append([
            i, m["title"][:46], m["words"],
            sr["status"], sr["bits"], sr["span"], sr["windows"], "%.1f" % sr["density"], sr["edits"],
            lr["status"], lr["bits"], lr["span"], lr["windows"], "%.1f" % lr["density"], lr["edits"],
        ])
    lines.append(table(["#", "作品", "词数", "短报文", "bits", "span", "win", "bit/千词", "edits",
                        "长报文", "bits", "span", "win", "bit/千词", "edits"], rows))
    lines.append("")
    lines.append("## 23.3 汇总")
    lines.append("")
    lines.append("- " + summarize(short_rows, "短报文 216 bit"))
    lines.append("- " + summarize(long_rows, "长报文 704 bit"))
    lines.append("- 短报文成功时的容量密度中位数：%.1f bit/千词；长报文：%.1f bit/千词" % (
        statistics.median([r["density"] for r in short_rows if r["ok"]] or [0]),
        statistics.median([r["density"] for r in long_ok if r["ok"]] or [0])))
    if long_ok:
        lines.append("- 长报文不足槽位的作品数：%d/%d" % (
            len(long_rows) - len(long_ok), len(long_rows)))
    lines.append("")
    lines.append("## 23.4 中文剧情详解")
    lines.append("")
    lines.append("把 %d 篇中文剧情详解拼接成一个语料（%d 字符），只跑真实文本等价替换。" % (
        len(zh_meta), len(zh_text)))
    lines.append("")
    rows = [
        ["短报文 264 bit", zh_short["status"], zh_short["bits"], zh_short["span"],
         zh_short["span_chars"], zh_short["windows"], "%.1f" % zh_short["density"],
         "%.1f" % zh_short["density_chars"], zh_short["edits"], zh_short["why"]],
        ["长报文 1016 bit", zh_long["status"], zh_long["bits"], zh_long["span"],
         zh_long["span_chars"], zh_long["windows"], "%.1f" % zh_long["density"],
         "%.1f" % zh_long["density_chars"], zh_long["edits"], zh_long["why"]],
    ]
    lines.append(table(["报文", "状态", "bits", "span(词)", "字符跨度", "win",
                        "bit/千词", "bit/千字", "edits", "备注"], rows))
    lines.append("")
    lines.append("单位：`span(词)` 是 jieba 词数，`字符跨度` 是对应原文字符数；"
                 "`bit/千词` 按词数算，`bit/千字` 按字符数算。")
    lines.append("## 23.5 与论文表 5 的关系")
    lines.append("")
    lines.append("论文表 5 的两本长书给出英文约 29.5 bit/千词、中文约 17.4 bit/千字。"
                 "ZIM 是独立的外部语料，用于检查这个量级是否只在两本书上成立；"
                 "本实验中文短报文按字符跨度为 %.1f bit/千字（%.1f bit/千词），"
                 "具体数值见 23.3 与 23.4。" % (
                     zh_short["density_chars"], zh_short["density"]))
    lines.append("")
    lines.append("## 23.6 文风痕迹（英文示例）")
    lines.append("")
    if mixed_counts:
        lines.append("- 示例作品改动类型：%s" % "，".join("%s %d" % (k, v) for k, v in style_acc.items()))
        lines.append("- 每篇示例中出现“同一等价类两种形式并存”的类数：中位数 %.1f，范围 %d–%d" % (
            statistics.median(mixed_counts), min(mixed_counts), max(mixed_counts)))
    else:
        lines.append("- 未生成示例")
    lines.append("")
    lines.append("## 23.7 产物")
    lines.append("")
    lines.append("`results/23_zim_texts/` 下有 %d 组示例的 cover/stego/edit 文件，可直接 diff。" % len(examples))
    lines.append("")
    save("23_zim_realtext.md", "\n".join(lines))
    print("wrote results/23_zim_realtext.md")


if __name__ == "__main__":
    main()
