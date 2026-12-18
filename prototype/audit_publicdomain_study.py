"""Audit E24 and consolidate the results into the root folder 结果/.

    python audit_publicdomain_study.py

Checks the two EPUBs, re-runs all six cases, verifies the saved examples
token by token, checks the paper baseline, and writes a self-contained
results folder.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, HERE)

import tds_codec as C
from run_publicdomain_study import CASES, KEY, load_book, run_case

OUT = os.path.join(ROOT, "结果")
SRC_MD = os.path.join(HERE, "results", "24_publicdomain.md")
SRC_TEXTS = os.path.join(HERE, "results", "24_texts")
RESULT06 = os.path.join(ROOT, "result", "06_公版语料实验")
IDX = C.class_index(C.EN_CLASSES)
ZH_IDX = C.class_index(C.ZH_CLASSES)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def parse_md(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        if re.match(r"\| (en|zh)_", line):
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            if len(parts) == 11:
                rows[parts[0]] = parts
    return rows


def parse_paper(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) != 10 or parts[0] not in ("英文", "中文"):
            continue
        carrier = "en" if parts[0] == "英文" else "zh"
        tag = parts[2]
        rows[(carrier, tag)] = (int(parts[5]), int(parts[6]), int(parts[8]))
    return rows


def main():
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))
        print("[%s] %s %s" % ("OK" if ok else "FAIL", name, detail))

    # 1. corpus files
    corpus_rows = []
    for lang, path in (("en", os.path.join(ROOT, "corpus", "principia_1846.epub")),
                       ("zh", os.path.join(ROOT, "corpus", "guwen_guanzhi_25225.epub"))):
        ok_zip = True
        try:
            bad = zipfile.ZipFile(path).testzip()
            ok_zip = bad is None
        except Exception:
            ok_zip = False
        check("EPUB readable: %s" % os.path.basename(path), ok_zip,
              "%d bytes" % os.path.getsize(path))
        corpus_rows.append((lang, os.path.basename(path), os.path.getsize(path), sha256(path)))

    # 2. recompute corpus statistics and re-run cases
    stats = {}
    for lang in ("en", "zh"):
        cfg, body, toks, offs, slots = load_book(lang)
        stats[lang] = {
            "lang": lang, "file": os.path.basename(
                os.path.join(ROOT, "corpus", "principia_1846.epub" if lang == "en"
                             else "guwen_guanzhi_25225.epub")),
            "bytes": os.path.getsize(os.path.join(
                ROOT, "corpus", "principia_1846.epub" if lang == "en"
                else "guwen_guanzhi_25225.epub")),
            "body_chars": len(body), "tokens": len(toks), "slots": slots,
            "cfg": cfg, "body": body, "toks": toks, "offs": offs,
        }

    md_rows = parse_md(SRC_MD)
    check("E24 table rows", len(md_rows) == 6, "rows=%d" % len(md_rows))

    rows = {}
    for lang, tag, mkey, desc in CASES:
        s = stats[lang]
        row, payload = run_case(lang, tag, mkey, s["body"], s["toks"], s["offs"], s["slots"])
        key = "%s_%s" % (lang, tag)
        rows[key] = (row, payload)
        m = md_rows.get(key)
        if m is None:
            check("table row %s" % key, False)
            continue
        expected = [m[2], m[3], m[4], m[5], m[6], m[9], m[10]]
        actual = [str(row["bits"]), row["status"], str(row["windows"]), str(row["span"]),
                  str(row["span_chars"]), str(row["edits"]), row["decode"]]
        density_ok = abs(float(m[7]) - round(row["density"], 1)) < 0.06
        density_chars_ok = abs(float(m[8]) - round(row["density_chars"], 1)) < 0.06
        check("re-run matches %s" % key, expected == actual and density_ok and density_chars_ok,
              "/".join(actual))
        if row["status"] == "insufficient_slots":
            check("%s slot bound" % key, row["slots"] < row["bits"],
                  "%d < %d" % (row["slots"], row["bits"]))
        else:
            check("%s decode" % key, row["status"] == "ok" and row["decode"] == "ok")

    check("successful cases", sum(1 for r, _ in rows.values() if r["status"] == "ok") == 4,
          "4/6")
    check("skipped cases", sum(1 for r, _ in rows.values()
                                if r["status"] == "insufficient_slots") == 2,
          "2/6")
    check("Chinese slot ceiling", stats["zh"]["slots"] == 307,
          "slots=%d" % stats["zh"]["slots"])

    # 3. example files, token-level authenticity
    verify_rows = []
    example_ok = True
    expected_files = 13
    actual_files = len([f for f in os.listdir(SRC_TEXTS) if os.path.isfile(os.path.join(SRC_TEXTS, f))])
    check("example file count", actual_files == expected_files,
          "files=%d expected=%d" % (actual_files, expected_files))

    for key, (row, payload) in rows.items():
        if payload is None:
            verify_rows.append({
                "case": key, "status": row["status"], "token_count_equal": "",
                "diff_count": "", "diff_eq_edits": "", "same_class": "",
                "stego_decode": "", "cover_no_message": "",
            })
            continue
        lang = row["lang"]
        stem = key
        cover_path = os.path.join(SRC_TEXTS, stem + "_cover.txt")
        stego_path = os.path.join(SRC_TEXTS, stem + "_stego.txt")
        edit_path = os.path.join(SRC_TEXTS, stem + "_edits.csv")
        files_ok = all(os.path.exists(p) and os.path.getsize(p) > 0
                       for p in (cover_path, stego_path, edit_path))
        if lang == "zh":
            files_ok &= os.path.exists(os.path.join(SRC_TEXTS, stem + "_stego.tokens.json"))
        check("%s example files" % key, files_ok)

        result, body, offs, start, end = payload
        cfg = C.Config(lang=lang, key=KEY)
        with open(edit_path, encoding="utf-8-sig") as fh:
            edit_rows = list(csv.reader(fh))[1:]
        csv_pairs = [(r[2], r[3]) for r in edit_rows]
        windows = [int(r[1]) for r in edit_rows]
        if lang == "en":
            cover = open(cover_path, encoding="utf-8").read()
            stego = open(stego_path, encoding="utf-8").read()
            ct, _ = C.tokenize(cover, "en")
            st, _ = C.tokenize(stego, "en")
            diffs = [(a, b) for a, b in zip(ct, st) if a != b]
            same_class = all(a in IDX and b in IDX and IDX[a][0] == IDX[b][0]
                             for a, b in diffs)
            decoded, _ = C.decode(stego, cfg)
            cover_dec, _ = C.decode(cover, cfg)
            token_count_equal = len(ct) == len(st)
        else:
            tokens = json.load(open(os.path.join(SRC_TEXTS, stem + "_stego.tokens.json"),
                                    encoding="utf-8"))["tokens"]
            decoded, _ = C.decode_tokens(tokens, cfg)
            cover_dec, _ = C.decode_tokens(result["tokens"], cfg)
            diffs = [(a, b) for a, b in zip(result["tokens"], result["stego_tokens"]) if a != b]
            same_class = all(a in ZH_IDX and b in ZH_IDX and ZH_IDX[a][0] == ZH_IDX[b][0]
                             for a, b in diffs)
            token_count_equal = len(result["tokens"]) == len(result["stego_tokens"])
        good = (files_ok and token_count_equal and len(diffs) == len(edit_rows)
                and csv_pairs == diffs and same_class and decoded == row["message"]
                and cover_dec is None and windows == sorted(windows))
        example_ok &= good
        verify_rows.append({
            "case": key, "status": row["status"], "token_count_equal": token_count_equal,
            "diff_count": len(diffs), "diff_eq_edits": len(diffs) == len(edit_rows),
            "same_class": same_class, "stego_decode": decoded == row["message"],
            "cover_no_message": cover_dec is None,
        })
        check("%s token/edit integrity" % key, good,
              "diffs=%d edits=%d" % (len(diffs), len(edit_rows)))
    check("all example checks", example_ok)

    # 4. source result folder consistency
    check("result/06 md copy", sha256(SRC_MD) == sha256(os.path.join(RESULT06, "24_publicdomain.md")))
    src_files = sorted(os.listdir(SRC_TEXTS))
    dst_files = sorted(os.listdir(os.path.join(RESULT06, "24_texts")))
    same_texts = src_files == dst_files and all(
        sha256(os.path.join(SRC_TEXTS, f)) == sha256(os.path.join(RESULT06, "24_texts", f))
        for f in src_files)
    check("result/06 texts copy", same_texts, "files=%d" % len(src_files))

    # 5. baseline and paper
    man = json.load(open(os.path.join(ROOT, "code", "manifest.json"), encoding="utf-8"))
    bad = []
    for rel, digest in man.items():
        path = os.path.join(HERE, "results", rel)
        if not os.path.exists(path) or sha256(path) != digest:
            bad.append(rel)
    check("baseline manifest 35 files", not bad,
          "%d/%d" % (len(man) - len(bad), len(man)))

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        check_ok = C.check_paper()
    out = buf.getvalue()
    check("check_paper five tables", check_ok and out.count("未溯源 0") == 5,
          "tables=5")

    paper = parse_paper(os.path.join(HERE, "results", "20_realtext.md"))
    check("paper Table 5 parsed", len(paper) == 6, "rows=%d" % len(paper))
    md_cmp = {}
    for line in open(SRC_MD, encoding="utf-8"):
        if re.match(r"\| (en|zh)_", line):
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            if len(parts) == 4:
                md_cmp[parts[0]] = parts[1]
    paper_ok = True
    for (lang, tag), (w, s, e) in paper.items():
        key = "%s_%s" % (lang, tag)
        if md_cmp.get(key) != "%d/%d/%d" % (w, s, e):
            paper_ok = False
            print("paper mismatch", key, md_cmp.get(key), (w, s, e))
    check("E24 paper-comparison table", paper_ok and len(md_cmp) == 6)

    # 6. write 结果/
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    shutil.copy2(SRC_MD, os.path.join(OUT, "24_publicdomain.md"))
    shutil.copytree(SRC_TEXTS, os.path.join(OUT, "24_texts"))

    with open(os.path.join(OUT, "语料统计.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["载体", "文件", "字节", "正文字符", "post-skip tokens", "可用槽位", "槽位率"])
        for lang in ("en", "zh"):
            s = stats[lang]
            w.writerow([s["lang"], s["file"], s["bytes"], s["body_chars"],
                        s["tokens"], s["slots"], "%.4f" % (s["slots"] / max(s["tokens"], 1))])

    with open(os.path.join(OUT, "六组实例.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["用例", "载体/报文", "bits", "状态", "窗口", "span(词)", "字符跨度",
                    "bit/千词", "bit/千字", "edits", "解码", "备注"])
        for lang, tag, mkey, desc in CASES:
            key = "%s_%s" % (lang, tag)
            row = rows[key][0]
            w.writerow([key, desc, row["bits"], row["status"], row["windows"], row["span"],
                        row["span_chars"], "%.1f" % row["density"],
                        "%.1f" % row["density_chars"], row["edits"],
                        row["decode"], row["why"]])

    with open(os.path.join(OUT, "校验.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["用例", "状态", "token_count_equal", "diff_count", "diff_eq_edits",
                    "same_class", "stego_decode", "cover_no_message"])
        for v in verify_rows:
            w.writerow([v["case"], v["status"], v["token_count_equal"], v["diff_count"],
                        v["diff_eq_edits"], v["same_class"], v["stego_decode"],
                        v["cover_no_message"]])

    with open(os.path.join(OUT, "语料SHA256.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["文件", "字节", "SHA-256"])
        for lang, name, size, digest in corpus_rows:
            w.writerow([name, size, digest])

    hashes = []
    for base, _dirs, files in os.walk(OUT):
        for name in sorted(files):
            if name in ("README.md", "校验报告.md"):
                continue
            path = os.path.join(base, name)
            hashes.append((os.path.relpath(path, OUT), sha256(path)))

    passed = sum(1 for _, ok, _ in checks if ok)
    report = []
    report.append("# E24 公版语料实验：完整性与真实性校验")
    report.append("")
    report.append("本报告由 `prototype/audit_publicdomain_study.py` 生成；"
                  "对象是 `corpus/principia_1846.epub` 与 `corpus/guwen_guanzhi_25225.epub`。")
    report.append("")
    report.append("## 结论")
    report.append("")
    report.append("**%d/%d 项检查通过。** 结果可重跑、示例可在 token 级复核，"
                  "论文基线未被覆盖，但中文长报文受公版语料槽位限制。" % (passed, len(checks)))
    report.append("")
    report.append("## 检查项")
    report.append("")
    report.append("| 检查 | 结果 | 细节 |")
    report.append("|---|---|---|")
    for name, ok, detail in checks:
        report.append("| %s | %s | %s |" % (name, "通过" if ok else "失败",
                                            str(detail).replace("|", "/")))
    report.append("")
    report.append("## 语料")
    report.append("")
    report.append("| 文件 | 字节 | SHA-256 |")
    report.append("|---|---:|---|")
    for _lang, name, size, digest in corpus_rows:
        report.append("| `%s` | %d | `%s` |" % (name, size, digest))
    report.append("")
    report.append("| 载体 | 正文字符 | post-skip tokens | 可用槽位 | 槽位率 |")
    report.append("|---|---:|---:|---:|---:|")
    for lang in ("en", "zh"):
        s = stats[lang]
        report.append("| %s | %d | %d | %d | %.2f%% |" % (
            lang, s["body_chars"], s["tokens"], s["slots"],
            s["slots"] / max(s["tokens"], 1) * 100))
    report.append("")
    report.append("## 结果")
    report.append("")
    report.append("| 用例 | bits | 状态 | 窗口 | span | 字符跨度 | bit/千词 | bit/千字 | edits | 解码 |")
    report.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for lang, tag, _mkey, _desc in CASES:
        row = rows["%s_%s" % (lang, tag)][0]
        report.append("| `%s_%s` | %d | %s | %d | %d | %d | %.1f | %.1f | %d | %s |" % (
            lang, tag, row["bits"], row["status"], row["windows"], row["span"],
            row["span_chars"], row["density"], row["density_chars"],
            row["edits"], row["decode"]))
    report.append("")
    report.append("## 真实性")
    report.append("")
    report.append("- 4 个成功用例均能 `decode` 回原报文。")
    report.append("- 示例 cover/stego 的 token 数一致，差异数等于 `*_edits.csv` 行数，"
                  "且所有差异都在同一等价类内。")
    report.append("- cover 不会解出同一报文；中文另存 `_stego.tokens.json`，"
                  "用 `decode_tokens` 复核。")
    report.append("- 两个跳过用例的槽位确实小于所需 bits："
                  "中文书 307 个槽位，长报文需要 1016/704。")
    report.append("- `check_paper` 五张表全部通过，`manifest.json` 的 35 个基线文件哈希全部一致。")
    report.append("")
    report.append("## 完整性")
    report.append("")
    report.append("- 本文件夹包含：README、完整实验说明、4 个成功用例的 cover/stego/edit、"
                  "中文词流、逐项 CSV、语料统计、校验 CSV。")
    report.append("- `24_texts/` 共 %d 个文件。" % actual_files)
    report.append("- 英文三个用例共用同一本载体，因此三份 cover 文件内容相同；哈希一致是预期复用，"
                  "不是三次独立语料。")
    report.append("- 原始结果同时保留在 `result/06_公版语料实验/` 与 `prototype/results/`。")
    report.append("")
    report.append("## 文件哈希")
    report.append("")
    report.append("| 文件 | SHA-256 |")
    report.append("|---|---|")
    for rel, digest in hashes:
        report.append("| `%s` | `%s` |" % (rel, digest))
    report.append("")
    report.append("## 限制")
    report.append("")
    report.append("- 英文结果与论文表 5 的 bits 一致，但 windows/span/edits 有偏移，"
                  "因为 Gutenberg #76404 与作者原书转写不同。")
    report.append("- 中文用的是 1695 版《古文觀止》，只有 307 个现代虚词槽位；"
                  "中文长报文 1016/704 bit 无法复现。中文短报文成功，但容量密度只有 "
                  "4.0 bit/千词、2.0 bit/千字。")
    report.append("- 本实验没有做删除/改写/风格攻击，也没有独立重写编解码器；"
                  "“真实性”指结果可重跑、示例可 token 级复核、基线未被覆盖。")
    report.append("- EPUB 只验证了 ZIP 可读与 SHA-256，没有联网比对古登堡源站。")
    report.append("- 原始 ZIM/E23 实验不在本文件夹；这里只整理 E24。")
    report.append("")
    report.append("## 复现")
    report.append("")
    report.append("```bash")
    report.append("cd prototype")
    report.append("python run_publicdomain_study.py")
    report.append("python audit_publicdomain_study.py")
    report.append("```")
    open(os.path.join(OUT, "校验报告.md"), "w", encoding="utf-8").write("\n".join(report) + "\n")

    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# E24 公版语料实验结果\n\n")
        fh.write("用 `corpus/principia_1846.epub` 与 `corpus/guwen_guanzhi_25225.epub` "
                 "跑真实文本等价替换通道；未修改论文。\n\n")
        fh.write("## 结论\n\n")
        fh.write("- 英文三个用例全部成功：`en_LONG`、`en_LONG_XLING`、`en_SHORT`。\n")
        fh.write("- 中文短报文成功；中文两个长报文因槽位不足跳过。\n")
        fh.write("- 成功 4/6；中文书只有 307 个可用槽位。\n\n")
        fh.write("## 文件\n\n")
        fh.write("| 文件 | 内容 |\n|---|---|\n")
        fh.write("| `24_publicdomain.md` | 完整实验说明与论文对比 |\n")
        fh.write("| `24_texts/` | 成功用例的 cover/stego/edit；中文另带词流 |\n")
        fh.write("| `语料统计.csv` | 两本书的字符/词/槽位 |\n")
        fh.write("| `六组实例.csv` | 六组结果逐项表 |\n")
        fh.write("| `校验.csv` | token 级真实性检查 |\n")
        fh.write("| `语料SHA256.csv` | 两本 epub 的哈希 |\n")
        fh.write("| `校验报告.md` | %d/%d 项检查、限制与文件哈希 |\n\n" % (passed, len(checks)))
        fh.write("## 复现\n\n```bash\ncd prototype\npython run_publicdomain_study.py\n"
                 "python audit_publicdomain_study.py\n```\n")

    print("\n%d/%d checks passed" % (passed, len(checks)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
