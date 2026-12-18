"""命令行入口：编码 / 解码 / 自检。

    python code/cli.py encode --lang en --corpus <epub> --message "ALTAIR ETA 1430" -o out.txt
    python code/cli.py decode --lang en --corpus <epub> --text out.txt
    python code/cli.py selftest

所有参数都可以在命令行覆盖，也可以直接 import tds_codec 用 Config 调用。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tds_codec as C

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CORPUS = {
    "en": os.path.join(REPO, "corpus", "principia_1846.epub"),
    "zh": os.path.join(REPO, "corpus", "guwen_guanzhi_25225.epub"),
}


def cfg_from(args) -> C.Config:
    return C.Config(key=args.key, lang=args.lang, channel=args.channel,
                    window=args.window, sync_bits=args.sync_bits,
                    len_bits=args.len_bits, crc_bits=args.crc_bits,
                    ext_classes=getattr(args, "ext_classes", False))


def cmd_encode(args):
    cfg = cfg_from(args)
    body, toks, offs = C.load_corpus(args.corpus, cfg)
    r = C.encode(body, toks, offs, args.message, cfg)
    out = args.out or "stego.txt"
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(r["text"])
    side = out + ".tokens.json"
    with open(side, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"tokens": r["stego_tokens"]}, fh, ensure_ascii=False)
    print(f"bits={r['bits']} windows={r['windows']} span={r['span']} edits={len(r['edits'])}")
    print(f"stego text -> {out}\ntokens     -> {side}")
    return 0


def cmd_decode(args):
    cfg = cfg_from(args)
    if args.tokens:
        toks = json.load(open(args.tokens, encoding="utf-8"))["tokens"]
        msg, why = C.decode_tokens(toks, cfg)
    else:
        text = open(args.text, encoding="utf-8").read()
        msg, why = C.decode(text, cfg)
    if msg is None:
        print(f"no message ({why})", file=sys.stderr)
        return 2
    print(msg)
    return 0


def cmd_selftest(args):
    ok = C.selftest(args.corpus_en, args.corpus_zh)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="分布域文本隐写：编码 / 解码")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("encode", help="把消息编进文本")
    e.add_argument("--lang", default="en", choices=["en", "zh"])
    e.add_argument("--corpus", default=None)
    e.add_argument("--message", required=True)
    e.add_argument("--key", default="tds-default-key")
    e.add_argument("--channel", default="equiv", choices=["equiv", "order"])
    e.add_argument("--ext-classes", action="store_true", dest="ext_classes",
                   help="中文使用扩展等价类（繁简异体字，槽位 307→4205，解码须用词流）")
    e.add_argument("--window", type=int, default=500)
    e.add_argument("--sync-bits", type=int, default=8, dest="sync_bits")
    e.add_argument("--len-bits", type=int, default=16, dest="len_bits")
    e.add_argument("--crc-bits", type=int, default=8, dest="crc_bits")
    e.add_argument("-o", "--out", default=None)
    e.set_defaults(func=cmd_encode)

    d = sub.add_parser("decode", help="从文本（或词流）恢复消息")
    d.add_argument("--lang", default="en", choices=["en", "zh"])
    d.add_argument("--corpus", default=None)
    d.add_argument("--text", default=None)
    d.add_argument("--tokens", default=None, help="中文建议提供 encode 生成的词流文件")
    d.add_argument("--key", default="tds-default-key")
    d.add_argument("--channel", default="equiv")
    d.add_argument("--ext-classes", action="store_true", dest="ext_classes",
                   help="中文使用扩展等价类（与 encode 端一致）")
    d.add_argument("--window", type=int, default=500)
    d.add_argument("--sync-bits", type=int, default=8, dest="sync_bits")
    d.add_argument("--len-bits", type=int, default=16, dest="len_bits")
    d.add_argument("--crc-bits", type=int, default=8, dest="crc_bits")
    d.set_defaults(func=cmd_decode)

    for name, helptext, fn in (("export", "重建 result/（表、原文/密文、图）", C.export_paper),
                               ("figures", "重绘三张图（英文标注）", C.draw_figures),
                               ("check", "核对论文每张表的数值都能溯源", C.check_paper),
                               ("verify", "跑完所有实验并核对结果哈希", C.verify_all)):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("--check", action="store_true")
        sp.set_defaults(func=lambda a, fn=fn: 0 if fn(check=a.check) in (None, True) else 1)

    s = sub.add_parser("selftest", help="重跑论文表 5 的六组实例")
    s.add_argument("--corpus-en", default=DEFAULT_CORPUS["en"])
    s.add_argument("--corpus-zh", default=DEFAULT_CORPUS["zh"])
    s.set_defaults(func=cmd_selftest)

    args = ap.parse_args()
    if getattr(args, "corpus", None) is None and hasattr(args, "lang"):
        args.corpus = DEFAULT_CORPUS[args.lang]
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
