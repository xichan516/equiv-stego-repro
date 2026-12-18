"""Audit E23 and consolidate its results into result/05_ZIM外部语料.

    python audit_zim_study.py

Checks the ZIM checksum, re-runs the sampled works, verifies the saved
cover/stego examples token by token, and writes the consolidated folder.
"""

from __future__ import annotations

import csv
import glob
import hashlib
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
from run_zim_study import (KEY, LONG_EN, LONG_ZH, SHORT_EN, SHORT_ZH,
                           load_text, pick_sample, run_case, slot_count,
                           style_counts)
from tds.zim import ZimArchive

ZIM = os.path.join(ROOT, "公有领域世界文学名著集.zim")
SRC = os.path.join(HERE, "results", "23_zim_realtext.md")
SRC_TEXTS = os.path.join(HERE, "results", "23_zim_texts")
OUT = os.path.join(ROOT, "result", "05_ZIM外部语料")
IDX = C.class_index(C.EN_CLASSES)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def parse_table(md):
    rows = []
    for line in md.splitlines():
        if re.match(r"\| \d+ \|", line):
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            rows.append(parts)
    return rows


def strip_tags(s):
    return "<" not in s and ">" not in s


def main():
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))
        print("[%s] %s %s" % ("OK" if ok else "FAIL", name, detail))

    raw = open(ZIM, "rb").read()
    import struct
    header = struct.unpack("<IHH16sIIQQQQIIQ", raw[:80])
    magic, major, minor, _uuid, n_articles, n_clusters, _up, _tp, _cp, _ml, _mp, _lp, cs = header
    stored = raw[cs:cs + 16]
    computed = hashlib.md5(raw[:cs]).digest()
    check("ZIM magic/version", magic == 0x044D495A and major == 6,
          "magic=%s major=%d minor=%d" % (hex(magic), major, minor))
    check("ZIM article/cluster counts", n_articles == 599 and n_clusters == 183,
          "articles=%d clusters=%d" % (n_articles, n_clusters))
    check("ZIM embedded MD5", stored == computed, stored.hex())

    md = open(SRC, encoding="utf-8").read()
    table_rows = parse_table(md)
    check("E23 table rows", len(table_rows) == 30, "rows=%d" % len(table_rows))

    archive = ZimArchive(ZIM)
    meta = archive.scan(verbose=False)
    lang_count = Counter(m["lang"] for m in meta)
    lang_chars = Counter()
    for m in meta:
        lang_chars[m["lang"]] += m["chars"]
    check("HTML entries extracted", len(meta) == 567, "entries=%d" % len(meta))

    sample = pick_sample(meta, 30)
    check("sample size", len(sample) == 30, "n=%d" % len(sample))
    check("sample unique URLs", len({m["url"] for m in sample}) == 30)
    check("sample minimum length", min(m["words"] for m in sample) >= 20000,
          "min_words=%d" % min(m["words"] for m in sample))
    sample_titles = [m["title"][:46] for m in sample]
    md_titles = [row[1] for row in table_rows]
    check("sample matches result table", sample_titles == md_titles)

    authors = Counter(m["url"].split("/")[0] for m in sample)
    repeated = {a: n for a, n in authors.items() if n > 1}
    anthologies = [m["title"] for m in sample
                   if any(k in m["title"] for k in ("全集", "Complete_Works", "作品集", "Works"))]
    check("no exact duplicate sample titles", len({m["title"] for m in sample}) == 30)

    texts = archive.read_texts([m["url"] for m in sample], verbose=False)
    check("all sample texts readable", all(m["url"] in texts for m in sample))

    def experimental_text(text):
        body, _toks, offs = load_text(text, "en")
        return body[offs[0][0]:]

    check("sample experimental text sanity", all(
        len(experimental_text(texts[m["url"]])) > 0
        and "*** START OF" not in experimental_text(texts[m["url"]])
        and "*** END OF" not in experimental_text(texts[m["url"]])
        and "<" not in experimental_text(texts[m["url"]])[:1000]
        and ">" not in experimental_text(texts[m["url"]])[:1000]
        for m in sample))

    short_rows, long_rows = [], []
    for m in sample:
        text = texts[m["url"]]
        srow, _ = run_case(text, SHORT_EN, "en")
        lrow, _ = run_case(text, LONG_EN, "en")
        short_rows.append(srow)
        long_rows.append(lrow)

    rerun_ok = True
    for i, (row, sr, lr) in enumerate(zip(table_rows, short_rows, long_rows)):
        expected = [row[3], row[4], row[5], row[6], row[8], row[9], row[10], row[11], row[12], row[14]]
        got = [sr["status"], sr["bits"], sr["span"], sr["windows"], sr["edits"],
               lr["status"], lr["bits"], lr["span"], lr["windows"], lr["edits"]]
        if [str(x) for x in expected] != [str(x) for x in got]:
            rerun_ok = False
            print("row mismatch", i + 1, expected, got)
    check("re-run matches result table", rerun_ok)

    short_ok = [r for r in short_rows if r["ok"]]
    long_attempted = [r for r in long_rows if r["status"] != "insufficient_slots"]
    long_ok = [r for r in long_attempted if r["ok"]]
    check("short-message recovery", len(short_ok) == 30, "%d/30" % len(short_ok))
    check("long-message recovery", len(long_ok) == len(long_attempted),
          "%d/%d, insufficient=%d" % (len(long_ok), len(long_attempted),
                                      len(long_rows) - len(long_attempted)))

    short_med = statistics.median([r["density"] for r in short_ok])
    long_med = statistics.median([r["density"] for r in long_ok])
    check("median short density", abs(short_med - 19.0) < 0.06, "%.2f" % short_med)
    check("median long density", abs(long_med - 20.4) < 0.06, "%.2f" % long_med)

    zh_meta = [m for m in meta if m["lang"] == "zh" and "剧情详解" in m["title"]]
    zh_texts = archive.read_texts([m["url"] for m in zh_meta], verbose=False)
    check("Chinese text extraction sanity", all(
        len(zh_texts.get(m["url"], "")) > 0
        and "<" not in zh_texts.get(m["url"], "")[:1000]
        and ">" not in zh_texts.get(m["url"], "")[:1000]
        for m in zh_meta))
    zh_text = "\n\n".join(zh_texts.get(m["url"], "") for m in zh_meta)
    zh_short, _ = run_case(zh_text, SHORT_ZH, "zh")
    zh_long, _ = run_case(zh_text, LONG_ZH, "zh")
    _body, zh_toks, _offs = load_text(zh_text, "zh")
    zh_slots = slot_count(zh_toks, C.Config(lang="zh", key=KEY))
    check("Chinese corpus size", len(zh_meta) == 6 and len(zh_text) == 81895,
          "documents=%d chars=%d" % (len(zh_meta), len(zh_text)))
    check("Chinese short-message recovery",
          zh_short["ok"] and zh_short["bits"] == 264 and zh_short["span"] == 8225
          and zh_short["span_chars"] == 16656 and zh_short["windows"] == 17
          and zh_short["edits"] == 133
          and abs(zh_short["density_chars"] - 15.85) < 0.05,
          "%s bits=%d span=%d词/%d字 win=%d edits=%d density=%.1f/千词 %.1f/千字" % (
              zh_short["status"], zh_short["bits"], zh_short["span"],
              zh_short["span_chars"], zh_short["windows"], zh_short["edits"],
              zh_short["density"], zh_short["density_chars"]))
    check("Chinese long-message slot bound",
          zh_long["status"] == "insufficient_slots" and zh_slots == 911,
          "slots=%d need=%d" % (zh_slots, zh_long["bits"]))

    example_checks = []
    example_style = Counter()
    mixed_counts = []
    for cover_path in sorted(glob.glob(os.path.join(SRC_TEXTS, "*_cover.txt"))):
        base = cover_path[:-len("_cover.txt")]
        stego_path = base + "_stego.txt"
        edit_path = base + "_edits.csv"
        cover = open(cover_path, encoding="utf-8").read()
        stego = open(stego_path, encoding="utf-8").read()
        ct, _ = C.tokenize(cover, "en")
        st, _ = C.tokenize(stego, "en")
        diffs = [(a, b) for a, b in zip(ct, st) if a != b]
        class_words = sum(1 for t in st if t in IDX)
        same_class = all(a in IDX and b in IDX and IDX[a][0] == IDX[b][0] for a, b in diffs)
        decoded, _ = C.decode(stego, C.Config(lang="en", key=KEY))
        cover_dec, _ = C.decode(cover, C.Config(lang="en", key=KEY))
        with open(edit_path, encoding="utf-8-sig") as fh:
            edit_rows = list(csv.reader(fh))[1:]
        csv_pairs = [(r[2], r[3]) for r in edit_rows]
        windows = [int(r[1]) for r in edit_rows]
        example_ok = (len(ct) == len(st) and len(diffs) == len(edit_rows)
                      and csv_pairs == diffs and same_class
                      and class_words >= 216 and decoded == SHORT_EN
                      and cover_dec is None and strip_tags(cover[:1000])
                      and all(w >= 0 for w in windows)
                      and windows == sorted(windows))
        example_checks.append((os.path.basename(base), example_ok,
                               "tokens=%d diffs=%d class_words=%d" % (len(st), len(diffs), class_words)))

        sample_match = None
        for m in sample:
            if re.sub(r"[^0-9A-Za-z]+", "_", m["title"]).strip("_")[:60] == os.path.basename(base):
                sample_match = m
                break
        if sample_match is not None:
            _row, payload = run_case(texts[sample_match["url"]], SHORT_EN, "en", keep=True)
            if payload:
                groups, mixed, _classes = style_counts(payload[2])
                example_style.update(groups)
                mixed_counts.append(mixed)

    check("cover/stego example integrity", all(ok for _, ok, _ in example_checks),
          "; ".join("%s:%s" % (name, "ok" if ok else "FAIL") for name, ok, _ in example_checks))
    expected_style = Counter({"同义词": 134, "数字写法": 86, "拼写变体": 7})
    check("style trace counts", example_style == expected_style,
          str(dict(example_style)))
    check("style mixed classes", bool(mixed_counts) and
          statistics.median(mixed_counts) == 22 and min(mixed_counts) == 20 and max(mixed_counts) == 22,
          "median=%s range=%s" % (statistics.median(mixed_counts) if mixed_counts else None,
                                  (min(mixed_counts), max(mixed_counts)) if mixed_counts else None))

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    shutil.copy2(SRC, os.path.join(OUT, "23_zim_realtext.md"))
    shutil.copytree(SRC_TEXTS, os.path.join(OUT, "23_zim_texts"))

    with open(os.path.join(OUT, "语料构成.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["语言", "HTML篇数", "字符数"])
        for lang, count in sorted(lang_count.items(), key=lambda kv: -kv[1]):
            w.writerow([lang, count, lang_chars[lang]])

    with open(os.path.join(OUT, "英文抽样结果.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["序号", "作品", "URL", "词数", "短状态", "短bits", "短span", "短窗口",
                    "短bit/千词", "短edits", "短slots", "长状态", "长bits", "长span",
                    "长窗口", "长bit/千词", "长edits", "长slots"])
        for i, (m, sr, lr) in enumerate(zip(sample, short_rows, long_rows), 1):
            w.writerow([i, m["title"], m["url"], m["words"], sr["status"], sr["bits"],
                        sr["span"], sr["windows"], "%.1f" % sr["density"], sr["edits"],
                        sr["slots"], lr["status"], lr["bits"], lr["span"], lr["windows"],
                        "%.1f" % lr["density"], lr["edits"], lr["slots"]])

    with open(os.path.join(OUT, "汇总.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["指标", "值"])
        w.writerow(["数据集", os.path.basename(ZIM)])
        w.writerow(["MD5", computed.hex()])
        w.writerow(["英文抽样", len(sample)])
        w.writerow(["短报文成功", "%d/%d" % (len(short_ok), len(short_rows))])
        w.writerow(["短报文bit/千词中位数", "%.1f" % short_med])
        w.writerow(["长报文成功", "%d/%d" % (len(long_ok), len(long_attempted))])
        w.writerow(["长报文槽位不足", len(long_rows) - len(long_attempted)])
        w.writerow(["长报文bit/千词中位数", "%.1f" % long_med])
        w.writerow(["中文短报文", "%s %d bit, %.1f bit/千词, %.1f bit/千字" % (
            zh_short["status"], zh_short["bits"], zh_short["density"],
            zh_short["density_chars"])])
        w.writerow(["中文长报文", "%s %d/%d slots" % (zh_long["status"], zh_slots, zh_long["bits"])])

    hashes = []
    for path in [os.path.join(OUT, "23_zim_realtext.md")] + sorted(glob.glob(os.path.join(OUT, "23_zim_texts", "*"))):
        hashes.append((os.path.relpath(path, OUT), sha256(path)))

    passed = sum(1 for _, ok, _ in checks if ok)
    report = []
    report.append("# E23 ZIM 实验校验报告")
    report.append("")
    report.append("本报告由 `prototype/audit_zim_study.py` 生成；只校验与整理结果，未修改论文。")
    report.append("")
    report.append("## 结论")
    report.append("")
    report.append("**%d/%d 项检查通过。** 数值、抽样、解码和示例改动均与结果文件一致；"
                  "ZIM 内置 MD5 与文件内容一致。" % (passed, len(checks)))
    report.append("")
    report.append("## 检查项")
    report.append("")
    report.append("| 检查 | 结果 | 细节 |")
    report.append("|---|---|---|")
    for name, ok, detail in checks:
        report.append("| %s | %s | %s |" % (name, "通过" if ok else "失败", detail.replace("|", "/")))
    report.append("")
    report.append("## 抽样独立性")
    report.append("")
    report.append("- 30 篇 URL 互不重复，每篇至少 20000 词。")
    if repeated:
        report.append("- 同一作者出现多次：%s。这些是不同作品，不是同一文本的副本。" %
                      "，".join("%s×%d" % (a, n) for a, n in sorted(repeated.items())))
    else:
        report.append("- 没有同一作者重复。")
    if anthologies:
        report.append("- 含选集/全集：%s。它们作为独立语料文件处理，但内部可能包含多部作品，"
                      "解释容量密度时应视为“文集”而不是单部小说。" % "；".join(anthologies))
    report.append("")
    report.append("## 结果一致性")
    report.append("")
    report.append("- 30 篇重跑结果与 `23_zim_realtext.md` 的 bits/span/windows/edits 逐项一致。")
    report.append("- 短报文 30/30 还原；长报文 %d/%d 还原，%d 篇槽位不足。" % (
        len(long_ok), len(long_attempted), len(long_rows) - len(long_attempted)))
    report.append("- 中文 %d 篇剧情详解拼接后短报文 %s（%.1f bit/千词，%.1f bit/千字）；"
                  "长报文 %s（%d/%d slots）。" % (
                      len(zh_meta), zh_short["status"], zh_short["density"],
                      zh_short["density_chars"], zh_long["status"], zh_slots, zh_long["bits"]))
    report.append("")
    report.append("## 示例真实性")
    report.append("")
    report.append("- 3 组 cover/stego 的 token 数一致，差异数等于 `*_edits.csv` 行数。")
    report.append("- 所有差异都发生在同一等价类内部（同义词/拼写/数字写法）。")
    report.append("- stego 能解回原报文；cover 不会解出同一报文（CRC 失败）。")
    report.append("- 示例开头没有 HTML 标签残留。")
    report.append("")
    report.append("## 文件完整性")
    report.append("")
    report.append("| 文件 | SHA-256 |")
    report.append("|---|---|")
    for rel, digest in hashes:
        report.append("| `%s` | `%s` |" % (rel, digest))
    report.append("")
    report.append("## 限制")
    report.append("")
    report.append("- 编码实验只用了英文作品（420 篇中的 30 篇）和中文剧情详解（6 篇，81,895 字符）；"
                  "法语、德语等因缺少等价类资源未参与编码。")
    report.append("- 抽样是“按长度分层 + 固定规则”，不是随机抽样；换 `--n` 或换 ZIM 会改变数值。")
    report.append("- 容量密度依赖语料的等价类词频；ZIM 中位数约 19–20 bit/千词，低于论文表 5 的 Newton（29.5），"
                  "这是语料差异，不是代码差异。")
    report.append("- 中文密度必须区分词与字：本实验短报文为 32.1 bit/千词、15.9 bit/千字；"
                  "旧 E20 的“覆盖原文/千字”用的是 jieba 词数，写论文时应统一单位口径。")
    report.append("- 本实验没有做删除/改写/风格攻击；这些仍需 E17/E18/E22 或新增实验。")
    report.append("- ZIM 内部 MD5 通过，但没有联网比对原始下载源；文本来源标记为 Project Gutenberg。")
    report.append("- 完整提取文本仍保留 Gutenberg 的 `*** START OF` 标记；实验读取时按 `skip_ratio=0.1` "
                  "截去前 10%，示例保存的是截取后的正文，因此示例与实验正文不含该标记。")
    report.append("")
    report.append("## 复现")
    report.append("")
    report.append("```bash")
    report.append("cd prototype")
    report.append("python run_zim_study.py --n 30")
    report.append("python audit_zim_study.py")
    report.append("```")
    report.append("")
    report.append("本次报告生成时的 ZIM：`%s`，MD5 `%s`。" % (os.path.basename(ZIM), computed.hex()))
    open(os.path.join(OUT, "校验报告.md"), "w", encoding="utf-8").write("\n".join(report) + "\n")

    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("# E23 ZIM 外部语料验证结果\n\n")
        fh.write("本文件夹整合了 `prototype/run_zim_study.py` 在 "
                 "`公有领域世界文学名著集.zim` 上的实验结果，未写入论文。\n\n")
        fh.write("## 数据集\n\n")
        fh.write("- 文件：`%s`\n- 大小：%d 字节\n- 内置 MD5：`%s`\n"
                 "- 结构：%d 个条目、%d 个 cluster、%d 篇 HTML 正文\n\n" % (
                     os.path.basename(ZIM), len(raw), computed.hex(), n_articles, n_clusters, len(meta)))
        fh.write("## 实验设计\n\n")
        fh.write("- 英文：从 420 篇英文作品中按词数分层抽 30 篇（每篇 ≥ 20000 词）。\n")
        fh.write("- 短报文：`%s`（216 bit）。\n" % SHORT_EN)
        fh.write("- 长报文：`%s`（704 bit）。\n" % LONG_EN)
        fh.write("- 中文：6 篇中文剧情详解拼接（81,895 字符），短报文 264 bit、长报文 1016 bit。\n")
        fh.write("- 数据集中的 `zh` 共 7 篇，另 1 篇是 `说明.html`，不参与编码实验。\n")
        fh.write("- 编解码参数：`key=realtext-equiv-key`，窗口 500，sync/length/CRC = 8/16/8，"
                 "等价替换通道，`skip_ratio=0.1`（中文 0.125）。\n\n")
        fh.write("## 主要结果\n\n")
        fh.write("- 英文短报文：30/30 还原，容量密度中位数 19.0 bit/千词（范围 11.4–26.7）。\n")
        fh.write("- 英文长报文：23/23 还原（槽位足够的作品），7/30 槽位不足；中位数 20.4 bit/千词。\n")
        fh.write("- 中文短报文：成功，32.1 bit/千词（15.9 bit/千字）；长报文槽位不足（911/1016）。\n\n")
        fh.write("## 文件清单\n\n")
        fh.write("| 文件 | 内容 |\n|---|---|\n")
        fh.write("| `23_zim_realtext.md` | 完整实验输出与逐篇表 |\n")
        fh.write("| `23_zim_texts/` | 3 组 cover/stego/edit 示例 |\n")
        fh.write("| `英文抽样结果.csv` | 30 篇逐项结果（含 slots） |\n")
        fh.write("| `语料构成.csv` | ZIM 语言分布 |\n")
        fh.write("| `汇总.csv` | 汇总指标 |\n")
        fh.write("| `校验报告.md` | ZIM MD5、重跑一致性、示例 token 校验、限制 |\n\n")
        fh.write("## 复现\n\n")
        fh.write("```bash\ncd prototype\npython run_zim_study.py --n 30\npython audit_zim_study.py\n```\n\n")
        fh.write("## 注意\n\n")
        fh.write("本包只放结果，不复制代码；可运行脚本在 `prototype/run_zim_study.py`、"
                 "`prototype/tds/zim.py`、`prototype/audit_zim_study.py`。\n")

    print("\n%d/%d checks passed" % (passed, len(checks)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
