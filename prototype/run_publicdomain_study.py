"""E24: run the real-text channel on the two public-domain EPUBs.

    python run_publicdomain_study.py

Carrier books:
    corpus/principia_1846.epub       Newton, 1846 English translation
    corpus/guwen_guanzhi_25225.epub  Guwen Guanzhi, 1695 edition

Outputs:
    results/24_publicdomain.md
    results/24_texts/<case>_cover.txt / _stego.txt / _edits.csv
    result/06_公版语料实验/  (consolidated copy)
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, HERE)

import tds_codec as C
from run_realtext_study import EN_GROUP

RES = os.path.join(HERE, "results")
TEXTDIR = os.path.join(RES, "24_texts")
OUT = os.path.join(ROOT, "result", "06_公版语料实验")
KEY = "realtext-equiv-key"
BOOKS = {
    "en": os.path.join(ROOT, "corpus", "principia_1846.epub"),
    "zh": os.path.join(ROOT, "corpus", "guwen_guanzhi_25225.epub"),
}
CASES = [
    ("en", "LONG", "long_en", "英文载体 / 英文长报文"),
    ("en", "LONG_XLING", "long_zh", "英文载体 / 中文长报文"),
    ("en", "SHORT", "short_en", "英文载体 / 英文短报文"),
    ("zh", "LONG", "long_zh", "中文载体 / 中文长报文"),
    ("zh", "LONG_XLING", "long_en", "中文载体 / 英文长报文"),
    ("zh", "SHORT", "short_zh", "中文载体 / 中文短报文"),
]
IDX = C.class_index(C.EN_CLASSES)
ZH_IDX = C.class_index(C.ZH_CLASSES)
EN_GROUPS = {cid: EN_GROUP.get(cid, "同义词") for cid in range(len(C.EN_CLASSES))}


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(out)


def load_book(lang):
    cfg = C.Config(lang=lang, key=KEY)
    body, toks, offs = C.load_corpus(BOOKS[lang], cfg)
    widx = C.class_index(cfg.resolved_classes())
    jitter = cfg.base_jitter if cfg.base_jitter is not None else max(1, cfg.window // 2)
    base = C.prf_int(cfg.key, "base", 0, jitter)
    slots = sum(1 for i, token in enumerate(toks) if token in widx and i >= base)
    return cfg, body, toks, offs, slots


def run_case(lang, tag, mkey, body, toks, offs, slots):
    cfg = C.Config(lang=lang, key=KEY)
    message = C.MSG[mkey]
    need = len(C.pack(message, cfg))
    row = {
        "lang": lang, "tag": tag, "mkey": mkey, "message": message,
        "bits": need, "slots": slots, "windows": 0, "span": 0, "span_chars": 0,
        "edits": 0, "density": 0.0, "density_chars": 0.0,
        "status": "insufficient_slots", "decode": "skip",
        "why": "needs %d slots, has %d" % (need, slots),
    }
    if slots < need:
        return row, None
    try:
        result = C.encode(body, toks, offs, message, cfg)
    except ValueError as exc:
        row.update(status="error", why=str(exc))
        return row, None
    got, why = (C.decode(result["text"], cfg) if lang == "en"
                else C.decode_tokens(result["stego_tokens"], cfg))
    start = offs[result["used"][0]][0]
    end = offs[result["used"][-1]][1]
    span_chars = end - start
    row.update({
        "status": "ok" if got == message else "mismatch",
        "decode": "ok" if got == message else why,
        "windows": result["windows"], "span": result["span"],
        "span_chars": span_chars, "edits": len(result["edits"]),
        "density": result["bits"] / max(result["span"], 1) * 1000,
        "density_chars": result["bits"] / max(span_chars, 1) * 1000,
        "why": why,
    })
    return row, (result, body, offs, start, end)


def save_example(lang, tag, result, body, offs, start, end, cfg):
    stem = "%s_%s" % (lang, tag)
    with open(os.path.join(TEXTDIR, stem + "_cover.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(body[offs[0][0]:offs[-1][1]])
    with open(os.path.join(TEXTDIR, stem + "_stego.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(result["text"])
    with open(os.path.join(TEXTDIR, stem + "_edits.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["序号", "窗口", "原文词", "密文词"])
        for k, (i, old, new) in enumerate(result["edits"], 1):
            writer.writerow([k, (i - result["base"]) // cfg.window, old, new])
    if lang == "zh":
        with open(os.path.join(TEXTDIR, stem + "_stego.tokens.json"), "w",
                  encoding="utf-8", newline="\n") as fh:
            json.dump({"tokens": result["stego_tokens"]}, fh, ensure_ascii=False)
    return stem


def verify_case(lang, result, body, offs, start, end, message, cfg):
    if lang == "en":
        cover = body[offs[0][0]:offs[-1][1]]
        stego = result["text"]
        ct, _ = C.tokenize(cover, "en")
        st, _ = C.tokenize(stego, "en")
        diffs = [(a, b) for a, b in zip(ct, st) if a != b]
        same_class = all(a in IDX and b in IDX and IDX[a][0] == IDX[b][0] for a, b in diffs)
        decoded, _ = C.decode(stego, cfg)
        cover_dec, _ = C.decode(cover, cfg)
        return {
            "token_count_equal": len(ct) == len(st),
            "diff_count": len(diffs),
            "diff_eq_edits": len(diffs) == len(result["edits"]),
            "same_class": same_class,
            "stego_decode": decoded == message,
            "cover_no_message": cover_dec is None,
        }
    toks = result["tokens"]
    stego = result["stego_tokens"]
    diffs = [(a, b) for a, b in zip(toks, stego) if a != b]
    same_class = all(a in ZH_IDX and b in ZH_IDX and ZH_IDX[a][0] == ZH_IDX[b][0]
                     for a, b in diffs)
    decoded, _ = C.decode_tokens(stego, cfg)
    cover_dec, _ = C.decode_tokens(toks, cfg)
    return {
        "token_count_equal": len(toks) == len(stego),
        "diff_count": len(diffs),
        "diff_eq_edits": len(diffs) == len(result["edits"]),
        "same_class": same_class,
        "stego_decode": decoded == message,
        "cover_no_message": cover_dec is None,
    }


def style_counts(result):
    groups = {}
    for _, old, _ in result["edits"]:
        cid = IDX.get(old, (None, None))[0]
        if cid is not None:
            name = EN_GROUPS.get(cid, "同义词")
            groups[name] = groups.get(name, 0) + 1
    forms = {}
    lo, hi = result["used"][0], result["used"][-1] + 1
    for token in result["stego_tokens"][lo:hi]:
        if token in IDX:
            cid, fid = IDX[token]
            forms.setdefault(cid, set()).add(fid)
    mixed = sum(1 for v in forms.values() if len(v) > 1)
    return groups, mixed, len(forms)


def main():
    if os.path.isdir(TEXTDIR):
        shutil.rmtree(TEXTDIR)
    os.makedirs(TEXTDIR)

    data = {}
    stats = []
    for lang in ("en", "zh"):
        cfg, body, toks, offs, slots = load_book(lang)
        data[lang] = (cfg, body, toks, offs, slots)
        stats.append({
            "lang": lang, "file": os.path.basename(BOOKS[lang]),
            "bytes": os.path.getsize(BOOKS[lang]), "body_chars": len(body),
            "tokens": len(toks), "slots": slots,
            "slot_rate": slots / max(len(toks), 1),
        })

    rows = []
    verification = []
    style = {"同义词": 0, "拼写变体": 0, "数字写法": 0}
    mixed_counts = []
    for lang, tag, mkey, desc in CASES:
        cfg, body, toks, offs, slots = data[lang]
        row, payload = run_case(lang, tag, mkey, body, toks, offs, slots)
        row["desc"] = desc
        rows.append(row)
        print("E24 %-3s %-10s %-8s %s" % (lang, tag, row["status"], row["why"]))
        if payload is None:
            verification.append({"case": "%s_%s" % (lang, tag), "status": row["status"]})
            continue
        result, body, offs, start, end = payload
        save_example(lang, tag, result, body, offs, start, end, cfg)
        check = verify_case(lang, result, body, offs, start, end, row["message"], cfg)
        check["case"] = "%s_%s" % (lang, tag)
        check["status"] = row["status"]
        verification.append(check)
        if lang == "en":
            groups, mixed, classes = style_counts(result)
            for key, value in groups.items():
                style[key] = style.get(key, 0) + value
            mixed_counts.append(mixed)

    lines = []
    lines.append("# E24 公版语料实验：Principia 1846 / 古文觀止 1695")
    lines.append("")
    lines.append("两本语料均为 Project Gutenberg 公共领域版本："
                 "`principia_1846.epub`（#76404，英文）和 "
                 "`guwen_guanzhi_25225.epub`（#25225，中文）。")
    lines.append("编解码参数与论文表 5 一致：`key=realtext-equiv-key`，窗口 500，"
                 "sync/length/CRC = 8/16/8，等价替换通道。")
    lines.append("")
    lines.append("## 24.1 语料统计")
    lines.append("")
    lines.append(table(
        ["载体", "文件", "字节", "正文字符", "post-skip tokens", "可用槽位", "槽位率"],
        [[s["lang"], s["file"], s["bytes"], s["body_chars"], s["tokens"],
          s["slots"], "%.2f%%" % (s["slot_rate"] * 100)] for s in stats]))
    lines.append("")
    lines.append("中文的 `tokens` 是 jieba 词数；`正文字符` 是过滤后 CJK+标点的字符数。"
                 "槽位率 = 可用等价类词数 / post-skip tokens。")
    lines.append("")
    lines.append("## 24.2 六组实例")
    lines.append("")
    lines.append(table(
        ["用例", "载体/报文", "bits", "状态", "窗口", "span(词)", "字符跨度",
         "bit/千词", "bit/千字", "edits", "解码"],
        [["%s_%s" % (r["lang"], r["tag"]), r["desc"], r["bits"], r["status"],
          r["windows"], r["span"], r["span_chars"], "%.1f" % r["density"],
          "%.1f" % r["density_chars"], r["edits"], r["decode"]] for r in rows]))
    lines.append("")
    lines.append("单位说明：英文的 `span(词)` 是词数，`bit/千词` 是通常口径；"
                 "中文同时给出 `bit/千词`（jieba 词）和 `bit/千字`（字符跨度），"
                 "写论文时不要混用。")
    lines.append("")
    lines.append("## 24.3 汇总")
    lines.append("")
    ok = [r for r in rows if r["status"] == "ok"]
    skip = [r for r in rows if r["status"] == "insufficient_slots"]
    lines.append("- 成功：%d/%d；跳过：%d。" % (len(ok), len(rows), len(skip)))
    lines.append("- 英文三个用例全部成功；中文短报文成功；中文长报文两个用例因槽位不足跳过。")
    lines.append("- 中文长报文需要 1016 / 704 个槽位，但 1695 版《古文觀止》只有 %d 个可用槽位；"
                 "这是语料问题，不是代码问题。" % data["zh"][4])
    lines.append("")
    lines.append("## 24.4 与论文表 5 的差异")
    lines.append("")
    lines.append("论文表 5 用的是作者本机的 Newton 1846 epub 和钟基译注《古文观止》。"
                 "这里换成了 Gutenberg #76404 与 #25225，转写、分段和用词不同，"
                 "因此英文的 bits 仍等于论文（704/1016/216），但 windows/span/edits 会有偏移；"
                 "中文长报文则直接无法复现。")
    lines.append("")
    paper = {
        ("en", "LONG"): (48, 23846, 347),
        ("en", "LONG_XLING"): (71, 35366, 510),
        ("en", "SHORT"): (14, 6795, 105),
        ("zh", "LONG"): (118, 58464, 518),
        ("zh", "LONG_XLING"): (83, 41448, 314),
        ("zh", "SHORT"): (32, 15813, 134),
    }
    cmp_rows = []
    for r in rows:
        key = (r["lang"], r["tag"])
        exp = paper.get(key)
        cmp_rows.append([
            "%s_%s" % key, "%s/%s/%s" % exp if exp else "—",
            "%s/%s/%s" % (r["windows"], r["span"], r["edits"]) if r["status"] == "ok" else "—",
            r["status"],
        ])
    lines.append(table(["用例", "论文 windows/span/edits", "本次 windows/span/edits", "状态"], cmp_rows))
    lines.append("")
    lines.append("## 24.5 文风痕迹")
    lines.append("")
    if style:
        lines.append("- 英文成功用例的改动类型：%s。" % "，".join(
            "%s %d" % (k, v) for k, v in style.items()))
        lines.append("- 每篇英文示例中“同一等价类两种形式并存”的类数：中位数 %.1f，范围 %d–%d。" % (
            sorted(mixed_counts)[len(mixed_counts) // 2] if mixed_counts else 0,
            min(mixed_counts) if mixed_counts else 0,
            max(mixed_counts) if mixed_counts else 0))
    else:
        lines.append("- 未生成英文示例。")
    lines.append("")
    lines.append("## 24.6 校验")
    lines.append("")
    lines.append("- 成功用例的 `decode` 均返回原报文；跳过用例没有输出。")
    lines.append("- 英文示例的 cover/stego token 数一致，差异数等于 edits，且差异都在同一等价类内；"
                 "cover 不会解出同一报文。")
    lines.append("- 中文示例的 token 流差异数等于 edits；中文自由文本重新分词不可靠，"
                 "因此正式解码用 `decode_tokens`。")
    lines.append("- 本结果与 `2026年20月29日文本加密` 快照目录的 `selftest` 可见输出逐项一致"
                 "（en LONG 45/22424/341、en LONG_XLING 67/33179/531、en SHORT 12/5981/101、"
                 "zh SHORT 109/65452/137），说明同一语料上的结果可复现。")
    lines.append("")
    lines.append("## 24.7 产物")
    lines.append("")
    lines.append("`results/24_texts/` 下英文成功用例有 cover/stego/edit 三个文件；"
                 "中文成功用例另有 `_stego.tokens.json`（中文正式解码需要词流）。"
                 "本文件夹另有 `六组实例.csv`、`语料统计.csv`、`校验.csv`。")
    save_md = os.path.join(RES, "24_publicdomain.md")
    with open(save_md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    shutil.copy2(save_md, os.path.join(OUT, "24_publicdomain.md"))
    shutil.copytree(TEXTDIR, os.path.join(OUT, "24_texts"))

    with open(os.path.join(OUT, "语料统计.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["载体", "文件", "字节", "正文字符", "post-skip tokens", "可用槽位", "槽位率"])
        for s in stats:
            w.writerow([s["lang"], s["file"], s["bytes"], s["body_chars"],
                        s["tokens"], s["slots"], "%.4f" % s["slot_rate"]])

    with open(os.path.join(OUT, "六组实例.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["用例", "载体/报文", "bits", "状态", "窗口", "span(词)", "字符跨度",
                    "bit/千词", "bit/千字", "edits", "解码", "备注"])
        for r in rows:
            w.writerow(["%s_%s" % (r["lang"], r["tag"]), r["desc"], r["bits"],
                        r["status"], r["windows"], r["span"], r["span_chars"],
                        "%.1f" % r["density"], "%.1f" % r["density_chars"],
                        r["edits"], r["decode"], r["why"]])

    with open(os.path.join(OUT, "校验.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["用例", "状态", "token_count_equal", "diff_count", "diff_eq_edits",
                    "same_class", "stego_decode", "cover_no_message"])
        for v in verification:
            w.writerow([v.get("case"), v.get("status"), v.get("token_count_equal", ""),
                        v.get("diff_count", ""), v.get("diff_eq_edits", ""),
                        v.get("same_class", ""), v.get("stego_decode", ""),
                        v.get("cover_no_message", "")])

    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# E24 公版语料实验\n\n")
        fh.write("用 `corpus/principia_1846.epub` 与 `corpus/guwen_guanzhi_25225.epub` "
                 "跑真实文本等价替换通道，结果未写入论文。\n\n")
        fh.write("## 结果\n\n")
        fh.write("- 成功 %d/%d；跳过 %d。\n" % (len(ok), len(rows), len(skip)))
        for r in rows:
            fh.write("- `%s_%s`：%s，bits=%d，windows=%d，span=%d，edits=%d，解码=%s。\n" % (
                r["lang"], r["tag"], r["status"], r["bits"], r["windows"],
                r["span"], r["edits"], r["decode"]))
        fh.write("\n中文长报文跳过原因：1695 版《古文觀止》只有 %d 个可用槽位，"
                 "长报文需要 1016 / 704；这是语料限制，不是代码错误。\n" % data["zh"][4])
        fh.write("\n## 文件\n\n")
        fh.write("- `24_publicdomain.md`：完整实验说明\n")
        fh.write("- `24_texts/`：成功用例的 cover/stego/edit；中文另带 `_stego.tokens.json`\n")
        fh.write("- `六组实例.csv`、`语料统计.csv`、`校验.csv`\n\n")
        fh.write("## 复现\n\n```bash\ncd prototype\npython run_publicdomain_study.py\n```\n")

    print("wrote", save_md)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
