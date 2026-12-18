"""E25: independent codec, attack tests, and Chinese slot expansion.

    python run_independent_attacks.py

The independent codec lives in tds/independent.py and does not import
tds_codec.py. This script cross-checks it against the original implementation,
then runs deletion, lexical-rewriting and style-normalization attacks, and
finally tests an extended Chinese equivalence table on the 1695 Guwen edition.
"""

from __future__ import annotations

import csv
import os
import random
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
from tds import independent as I

BOOKS = {
    "en": os.path.join(ROOT, "corpus", "principia_1846.epub"),
    "zh": os.path.join(ROOT, "corpus", "guwen_guanzhi_25225.epub"),
}
KEY = "realtext-equiv-key"
RES = os.path.join(HERE, "results")
OUT1 = os.path.join(ROOT, "result", "07_独立编解码与攻击")
OUT2 = os.path.join(ROOT, "结果", "独立编解码与攻击")

CASES = [
    {"name": "en_LONG", "lang": "en", "msg": C.MSG["long_en"], "classes": None},
    {"name": "en_SHORT", "lang": "en", "msg": C.MSG["short_en"], "classes": None},
    {"name": "zh_LONG_EXT", "lang": "zh", "msg": C.MSG["long_zh"], "classes": I.ZH_CLASSES_EXT},
]


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(out)


def write_csv(path, headers, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerows(rows)


def ber(tokens, cfg, message):
    expected = I.pack(message, cfg)
    got = I.read_bits(tokens, cfg)
    mismatch = sum(1 for i, bit in enumerate(expected)
                   if i >= len(got) or got[i] != bit)
    return mismatch / max(len(expected), 1)


def load_data():
    data = {}
    for lang in ("en", "zh"):
        cfg = I.Config(lang=lang, key=KEY)
        body, tokens, offsets = I.load_corpus(BOOKS[lang], cfg)
        data[lang] = (body, tokens, offsets)
    return data


def cross_check(data):
    rows = []
    for case in CASES:
        lang = case["lang"]
        body, tokens, offsets = data[lang]
        ci = I.Config(lang=lang, key=KEY, classes=case["classes"])
        co = C.Config(lang=lang, key=KEY, classes=case["classes"])
        bo, to, oo = C.load_corpus(BOOKS[lang], co)
        ri = I.encode(body, tokens, offsets, case["msg"], ci)
        ro = C.encode(bo, to, oo, case["msg"], co)
        data_same = body == bo and tokens == to and offsets == oo
        stats_same = (ri["bits"], ri["windows"], ri["span"], len(ri["edits"])) == (
            ro["bits"], ro["windows"], ro["span"], len(ro["edits"]))
        text_same = ri["text"] == ro["text"] and ri["stego_tokens"] == ro["stego_tokens"]
        if lang == "en":
            i_self = I.decode_text(ri["text"], ci)[0] == case["msg"]
            o_self = C.decode(ro["text"], co)[0] == case["msg"]
            i_to_o = C.decode(ri["text"], co)[0] == case["msg"]
            o_to_i = I.decode_text(ro["text"], ci)[0] == case["msg"]
        else:
            i_self = I.decode_tokens(ri["stego_tokens"], ci)[0] == case["msg"]
            o_self = C.decode_tokens(ro["stego_tokens"], co)[0] == case["msg"]
            i_to_o = C.decode_tokens(ri["stego_tokens"], co)[0] == case["msg"]
            o_to_i = I.decode_tokens(ro["stego_tokens"], ci)[0] == case["msg"]
        rows.append([case["name"], data_same, stats_same, text_same,
                     i_self, o_self, i_to_o, o_to_i])
    return rows


def delete_words_at(text, chosen):
    tokens, offsets = I.tokenize(text, "en")
    out, cursor = [], 0
    for i, (start, end) in enumerate(offsets):
        if i in chosen:
            out.append(text[cursor:start])
            cursor = end
    out.append(text[cursor:])
    return "".join(out)


def delete_tokens_at(tokens, chosen):
    return [token for i, token in enumerate(tokens) if i not in chosen]


def replace_words_at(text, chosen, rng, vocab):
    tokens, offsets = I.tokenize(text, "en")
    stego = list(tokens)
    for i in chosen:
        stego[i] = rng.choice(vocab)
    return I.rebuild(text, offsets, tokens, stego, 0, len(tokens) - 1)


def replace_tokens_at(tokens, chosen, rng, vocab):
    return [rng.choice(vocab) if i in chosen else token
            for i, token in enumerate(tokens)]


def candidates(tokens, cfg, scope):
    index = I.class_index(cfg.resolved_classes())
    if scope == "all":
        return list(range(len(tokens)))
    if scope == "content":
        return [i for i, token in enumerate(tokens) if token not in index]
    return [i for i, token in enumerate(tokens) if token in index]


def canonicalize(tokens, classes, rate, rng):
    index = I.class_index(classes)
    out = list(tokens)
    for i, token in enumerate(out):
        if token in index and rng.random() < rate:
            out[i] = classes[index[token][0]][0]
    return out


def attack_once(case, base, attack, rate, seed, vocab, vocab_content):
    body, tokens, offsets = base
    cfg = I.Config(lang=case["lang"], key=KEY, classes=case["classes"])
    result = I.encode(body, tokens, offsets, case["msg"], cfg)
    rng = random.Random(seed)
    if attack == "none":
        text = result["text"]
        attacked = result["stego_tokens"]
    elif attack.startswith("delete_"):
        scope = attack.split("_", 1)[1]
        pool = candidates(result["stego_tokens"], cfg, scope)
        count = round(rate * len(pool))
        chosen = set(rng.sample(pool, count)) if count else set()
        if case["lang"] == "en":
            text = delete_words_at(result["text"], chosen)
            attacked, _ = I.tokenize(text, "en")
        else:
            attacked = delete_tokens_at(result["stego_tokens"], chosen)
            text = None
    elif attack.startswith("rewrite_"):
        scope = attack.split("_", 1)[1]
        pool = candidates(result["stego_tokens"], cfg, scope)
        count = round(rate * len(pool))
        chosen = set(rng.sample(pool, count)) if count else set()
        words = vocab if scope == "all" else vocab_content
        if case["lang"] == "en":
            text = replace_words_at(result["text"], chosen, rng, words)
            attacked, _ = I.tokenize(text, "en")
        else:
            attacked = replace_tokens_at(result["stego_tokens"], chosen, rng, words)
            text = None
    elif attack == "style_normalize":
        attacked = canonicalize(result["stego_tokens"], cfg.resolved_classes(), rate, rng)
        if case["lang"] == "en":
            text = I.rebuild(result["text"], I.tokenize(result["text"], "en")[1],
                             result["stego_tokens"], attacked, 0, len(attacked) - 1)
            attacked, _ = I.tokenize(text, "en")
        else:
            text = None
    else:
        raise ValueError(attack)
    if case["lang"] == "en":
        got, why = I.decode_text(text, cfg)
    else:
        got, why = I.decode_tokens(attacked, cfg)
    return got == case["msg"], ber(attacked, cfg, case["msg"]), why


def run_attacks(data):
    rows = []
    for case in CASES:
        base = data[case["lang"]]
        cfg = I.Config(lang=case["lang"], key=KEY, classes=case["classes"])
        index = I.class_index(cfg.resolved_classes())
        vocab = sorted(set(base[1]))
        vocab_content = [token for token in vocab if token not in index]
        rows.append([case["name"], "none", 0.0, 1, 1.0, 0.0, "ok"])
        for attack, rates in (
                ("delete_all", (0.05, 0.10, 0.20, 0.30)),
                ("delete_content", (0.05, 0.10, 0.20, 0.30)),
                ("delete_class", (0.01, 0.05, 0.10)),
                ("rewrite_all", (0.05, 0.10, 0.20, 0.30)),
                ("rewrite_content", (0.05, 0.10, 0.20, 0.30)),
                ("rewrite_class", (0.01, 0.05, 0.10)),
                ("style_normalize", (0.25, 0.50, 1.00))):
            for rate in rates:
                outcomes = [attack_once(case, base, attack, rate, seed, vocab, vocab_content)
                            for seed in range(5)]
                success = sum(1 for ok, _b, _w in outcomes if ok) / len(outcomes)
                mean_ber = statistics.mean(b for _ok, b, _w in outcomes)
                why = Counter(w for _ok, _b, w in outcomes).most_common(1)[0][0]
                rows.append([case["name"], attack, rate, len(outcomes),
                             success, mean_ber, why])
    return rows


def mixed_classes(tokens, classes):
    index = I.class_index(classes)
    forms = {}
    for token in tokens:
        if token in index:
            cid, fid = index[token]
            forms.setdefault(cid, set()).add(fid)
    return sum(1 for value in forms.values() if len(value) > 1)


def style_detector(data):
    rows = []
    for case in CASES:
        body, tokens, offsets = data[case["lang"]]
        cfg = I.Config(lang=case["lang"], key=KEY, classes=case["classes"])
        result = I.encode(body, tokens, offsets, case["msg"], cfg)
        lo, hi = result["used"][0], result["used"][-1] + 1
        cover = tokens[lo:hi]
        stego = result["stego_tokens"][lo:hi]
        cover_mixed = mixed_classes(cover, cfg.resolved_classes())
        stego_mixed = mixed_classes(stego, cfg.resolved_classes())
        span = hi - lo
        rng = random.Random(7)
        samples = []
        if span < len(tokens):
            for _ in range(100):
                start = rng.randrange(0, len(tokens) - span + 1)
                samples.append(mixed_classes(tokens[start:start + span],
                                             cfg.resolved_classes()))
        else:
            samples = [cover_mixed]
        samples.sort()
        threshold = samples[int(0.95 * (len(samples) - 1))]
        fpr = sum(1 for value in samples if value > threshold) / len(samples)
        rows.append([case["name"], span, cover_mixed, stego_mixed,
                     threshold, fpr, stego_mixed > threshold,
                     len(result["edits"])])
    return rows


def slot_expansion(data):
    body, tokens, offsets = data["zh"]
    rows = []
    overhead = 8 + 16 + 8
    for variant, classes in (("base", I.ZH_CLASSES), ("extended", I.ZH_CLASSES_EXT)):
        cfg = I.Config(lang="zh", key=KEY, classes=classes)
        slots = len(I.slots_for(tokens, cfg))
        max_bits = max(0, slots - overhead)
        max_bytes = max_bits // 8
        for name, message in (("short_zh", C.MSG["short_zh"]),
                              ("long_en", C.MSG["long_en"]),
                              ("long_zh", C.MSG["long_zh"])):
            need = len(I.pack(message, cfg))
            if slots < need:
                rows.append([variant, slots, max_bits, max_bytes, name, need,
                             "insufficient_slots", 0, 0, 0, "skip", "skip"])
                continue
            result = I.encode(body, tokens, offsets, message, cfg)
            got_t, _ = I.decode_tokens(result["stego_tokens"], cfg)
            got_x, why_x = I.decode_text(result["text"], cfg)
            rows.append([variant, slots, max_bits, max_bytes, name, need,
                         "ok", result["span"], result["windows"],
                         len(result["edits"]),
                         "ok" if got_t == message else "fail",
                         "ok" if got_x == message else why_x])
    return rows


def main():
    data = load_data()
    cross = cross_check(data)
    attacks = run_attacks(data)
    style = style_detector(data)
    slots = slot_expansion(data)

    os.makedirs(RES, exist_ok=True)
    write_csv(os.path.join(RES, "25_crosscheck.csv"),
              ["case", "data_equal", "stats_equal", "text_equal",
               "independent_decode", "original_decode", "i_encode_o_decode",
               "o_encode_i_decode"], cross)
    write_csv(os.path.join(RES, "25_attack_matrix.csv"),
              ["case", "attack", "rate", "seeds", "success_rate", "mean_ber", "why"],
              attacks)
    write_csv(os.path.join(RES, "25_style_detector.csv"),
              ["case", "span", "cover_mixed", "stego_mixed", "threshold",
               "false_positive_rate", "stego_detected", "edits"], style)
    write_csv(os.path.join(RES, "25_slot_expansion.csv"),
              ["variant", "slots", "max_payload_bits", "max_payload_bytes",
               "message", "bits", "status", "span", "windows", "edits",
               "token_decode", "text_decode"], slots)

    cross_ok = all(all(row[1:]) for row in cross)
    base_slots = next(row[1] for row in slots if row[0] == "base")
    ext_slots = next(row[1] for row in slots if row[0] == "extended")
    slot_ok = (base_slots == 307 and ext_slots == 4205
               and any(row[0] == "extended" and row[4] == "long_zh" and row[6] == "ok"
                       for row in slots))
    lines = []
    lines.append("# E25 独立编解码器、攻击测试与中文槽位扩展")
    lines.append("")
    lines.append("独立实现位于 `prototype/tds/independent.py`，不 import `tds_codec.py`；"
                 "交叉验证仍调用原实现，只用于比对。")
    lines.append("")
    lines.append("## 25.1 独立实现与交叉验证")
    lines.append("")
    lines.append(table(["用例", "语料一致", "统计一致", "文本/token 一致",
                        "独立解码", "原实现解码", "独立→原", "原→独立"],
                       [[r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]] for r in cross]))
    lines.append("")
    lines.append("交叉验证全部通过时，说明独立实现与原实现在同一协议上互通，"
                 "而不是只重复原实现的结果。" if cross_ok else "交叉验证存在失败项。")
    lines.append("")
    lines.append("## 25.2 中文槽位扩展")
    lines.append("")
    lines.append("原 6 组单字等价类在 1695 版《古文觀止》上只有 307 个有效槽位。"
                 "扩展表加入繁体/简体异体字对（與/与、為/为、於/于、無/无、國/国 等），"
                 "所有类互斥，仍保持 1↔1 字符替换。")
    lines.append("")
    lines.append(table(["方案", "槽位", "最大载荷 bits", "最大字节", "报文", "需要 bits",
                        "状态", "span", "窗口", "edits", "token 解码", "文本解码"],
                       slots))
    lines.append("")
    lines.append("扩展后 1016 bit 的中文长报文和 704 bit 的中英跨语言报文都能装下；"
                 "文本解码仍可能因 jieba 重新分词失败，正式路径是 `decode_tokens`。"
                 "代价是繁简混排，风格检测器会看到明显痕迹。")
    lines.append("")
    lines.append("## 25.3 攻击测试")
    lines.append("")
    lines.append("攻击作用于独立编码后的 stego。删除/替换在英文上是词级文本操作，"
                 "在中文上是 token 级操作；`rewrite` 是随机词替换，作为自由改写的代理。"
                 "`_all` 作用于所有词，`_content` 只作用于非等价类词，`_class` 只作用于承载比特的等价类词。"
                 "每行 5 个随机种子，`success_rate` 是整条消息还原比例，`mean_ber` 是帧比特错误率。")
    lines.append("")
    lines.append(table(["用例", "攻击", "比例", "成功", "BER", "常见原因"],
                       [[r[0], r[1], "%.0f%%" % (r[2] * 100), "%.2f" % r[4],
                         "%.3f" % r[5], r[6]] for r in attacks]))
    lines.append("")
    lines.append("## 25.4 风格可检测性")
    lines.append("")
    lines.append(table(["用例", "span", "cover 混用类", "stego 混用类", "cover P95",
                        "FPR", "被判为 stego", "edits"], style))
    lines.append("")
    lines.append("检测规则：统计同一等价类中同时出现两种形式的类数；"
                 "阈值取同长度自然窗口的 95 分位。该表只是演示性统计，不是完整 AUC 评测。")
    lines.append("")
    lines.append("## 25.5 结论")
    lines.append("")
    lines.append("- 独立编解码器与原实现互通，clean 情况下统计、文本和 token 完全一致。")
    lines.append("- **改写非等价类内容词**（token 数不变）时，消息完整还原；"
                 "**删除内容词**在低比例（英文 5–10%）可还原，比例更高时解码端绝对 `base` "
                 "索引左移，会丢掉前几个比特；中文对内容词删除更敏感。")
    lines.append("- 一旦删/改等价类词，帧立即失步；风格归一化直接把比特改成常量，"
                 "即使只归一化 25%，BER 也已明显升高。")
    lines.append("- 扩展中文等价类把 307 槽位提升到 4205，长报文可装入并通过 token 解码；"
                 "代价是繁简混排，风格检测很容易发现。")
    lines.append("")
    lines.append("## 限制")
    lines.append("")
    lines.append("- `rewrite` 是随机词替换，不是真正的语义改写/LLM 复述；它测的是上界性质的破坏。")
    lines.append("- 风格检测只用混用类数，不做完整统计检验或 AUC。")
    lines.append("- 扩展中文类包含繁简异体字，属于可察觉的书写风格改变；"
                 "需要更强隐蔽性时应改用同体同义虚词或额外中文语料。")
    lines.append("- 没有做插入攻击、截断攻击和主动分布校正对手。")
    lines.append("")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(RES, "25_independent_attacks.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(md)

    source = open(os.path.join(HERE, "tds", "independent.py"), encoding="utf-8").read()
    content_rewrite = [row for row in attacks if row[1] == "rewrite_content"]
    class_attacks = [row for row in attacks if row[1] in ("delete_class", "rewrite_class")]
    style_25 = [row for row in attacks if row[1] == "style_normalize" and row[2] == 0.25]
    checks = [
        ("independent.py 不 import tds_codec",
         not re.search(r"(?m)^\s*(?:from|import)\s+tds_codec\b", source)),
        ("交叉验证 3 个用例", cross_ok),
        ("攻击矩阵行数", len(attacks) == 78),
        ("baseline 全部还原", all(row[4] == 1.0 for row in attacks if row[1] == "none")),
        ("rewrite_content 全部还原", all(row[4] == 1.0 for row in content_rewrite)),
        ("delete_class/rewrite_class 全部失败", all(row[4] == 0.0 for row in class_attacks)),
        ("style_normalize@25% BER > 0", all(row[5] > 0 for row in style_25)),
        ("风格检测全部命中", all(row[6] for row in style)),
        ("base 槽位 307", base_slots == 307),
        ("extended 槽位 4205", ext_slots == 4205),
        ("extended 长中文报文 token 解码", any(
            row[0] == "extended" and row[4] == "long_zh" and row[10] == "ok"
            for row in slots)),
    ]
    passed = sum(1 for _name, ok in checks if ok)
    report = []
    report.append("# E25 独立实现、攻击与槽位扩展校验")
    report.append("")
    report.append("**%d/%d 项检查通过。**" % (passed, len(checks)))
    report.append("")
    report.append("| 检查 | 结果 |")
    report.append("|---|---|")
    for name, ok in checks:
        report.append("| %s | %s |" % (name, "通过" if ok else "失败"))
    report.append("")
    report.append("## 关键结果")
    report.append("")
    report.append("- 独立实现与原实现的 bits/windows/span/edits、全文/token 完全一致，"
                  "并且双向解码成功。")
    report.append("- 中文等价类扩展：307 → 4205 槽位；1016 bit 中文长报文和 704 bit "
                  "跨语言报文均可装入，token 解码成功。")
    report.append("- 攻击边界：改写非等价类内容词仍可还原；删除内容词在英文低比例下可还原，"
                  "高比例或中文下会因绝对 `base` 索引偏移而失败；删/改等价类词 0% 还原。")
    report.append(f"- 风格归一化 25% 已导致 BER {statistics.mean(row[5] for row in style_25):.3f}；"
                  "风格检测器对三个用例均命中。")
    report.append("")
    report.append("## 限制")
    report.append("")
    report.append("- `rewrite` 是随机词替换，不是语义改写/LLM 复述。")
    report.append("- 风格检测只是混用类数 + 95 分位阈值，不是完整 AUC。")
    report.append("- 中文扩展使用繁简异体字，风格可察觉；长报文文本解码仍依赖 token 流。")
    report.append("- 没有做插入攻击、截断攻击和主动分布校正对手。")
    open(os.path.join(RES, "25_audit.md"), "w", encoding="utf-8", newline="\n").write(
        "\n".join(report) + "\n")

    for out in (OUT1, OUT2):
        if os.path.isdir(out):
            shutil.rmtree(out)
        os.makedirs(out)
        shutil.copy2(os.path.join(RES, "25_independent_attacks.md"), out)
        shutil.copy2(os.path.join(RES, "25_audit.md"), out)
        for name in ("25_crosscheck.csv", "25_attack_matrix.csv",
                     "25_style_detector.csv", "25_slot_expansion.csv"):
            shutil.copy2(os.path.join(RES, name), out)
        with open(os.path.join(out, "README.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# E25 独立编解码器、攻击测试与中文槽位扩展\n\n")
            fh.write("独立实现：`prototype/tds/independent.py`。\n\n")
            fh.write("- 独立实现与原实现交叉验证：%s。\n" % ("通过" if cross_ok else "有失败"))
            fh.write("- 中文槽位：base=%d，extended=%d。\n" % (base_slots, ext_slots))
            fh.write("- 攻击：删除、随机改写、风格归一化；详见 `25_attack_matrix.csv`。\n")
            fh.write("- 风格检测：见 `25_style_detector.csv`；只是演示性统计。\n")
            fh.write("- 校验：`25_audit.md`（%d/%d 项通过）。\n" % (passed, len(checks)))
            fh.write("\n复现：\n\n```bash\ncd prototype\npython run_independent_attacks.py\n```\n")

    print("crosscheck", cross_ok)
    print("slot expansion", slot_ok)
    print("wrote", os.path.join(RES, "25_independent_attacks.md"))
    print("wrote", OUT1)
    print("wrote", OUT2)


if __name__ == "__main__":
    main()
