"""E28: 神经语言模型困惑度检查（独立实验包，支持多模型 / GPU）。

    python run_neural_lm_study.py [--model distilgpt2] [--limit N] [--device auto]

给真实文本通道的 22 个用例（论文表 5 六组 + 多语种十六组）在改动区间上分别计算
cover 与 stego 的神经 LM 困惑度：固定窗口 1024 / 步长 512 的 teacher-forced NLL，
每个文本取区间前 4096 token（固定预算，两侧同口径）。

默认模型 distilgpt2（82M，CPU float32，逐字节确定性，与既有结果一致）。
--model 可换更大模型（如 Qwen/Qwen2.5-1.5B，多语种，GPU bf16；GPU 浮点结果在
小数末位可能有 1e-4 级抖动，报告值取单次运行）。

输出：results/28_neural_lm_<模型名>.md
"""

from __future__ import annotations

import argparse
import os
import sys

# huggingface.co 在本机网络不可达，走国内镜像 hf-mirror.com
# （能直连 HF 的机器可注释掉这一行）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# 模型缓存放 D 盘独立文件夹（系统环境变量 HF_HOME 未生效时兜底）
os.environ.setdefault("HF_HOME", r"D:\模型缓存\huggingface")

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "prototype"))

import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import tds_codec as C
from tds import independent as I
from tds.multilingual import JA_CLASSES, RU_CLASSES, FR_CLASSES, DE_CLASSES
from run_multilingual_study import BOOKS, load_book, SHORT, LONG

RES = os.path.join(HERE, "results")
MAX_LEN = 1024
STRIDE = 512
BUDGET = 4096   # 每个文本评分的 token 预算


def perplexity(model, tokenizer, text, device):
    enc = tokenizer(text, return_tensors="pt")
    seq_len = enc.input_ids.size(1)
    if seq_len == 0:
        return float("nan")
    nlls = []
    prev_end = 0
    with torch.no_grad():
        for begin in range(0, seq_len, STRIDE):
            end = min(begin + MAX_LEN, seq_len)
            trg_len = end - prev_end
            input_ids = enc.input_ids[:, begin:end].to(device)
            target_ids = input_ids.clone()
            target_ids[:, :-trg_len] = -100
            outputs = model(input_ids=input_ids, labels=target_ids)
            nlls.append(outputs.loss * trg_len)
            prev_end = end
            if end == seq_len:
                break
    ppl = torch.exp(torch.stack(nlls).sum() / max(prev_end, 1))
    return float(ppl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个用例（试跑用）")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cuda" if args.device == "cuda"
        else "cpu")
    use_gpu = device.type == "cuda"
    if use_gpu:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.manual_seed(0)

    # Qwen 等大模型用 bf16；distilgpt2 保持 float32（与既有 CPU 结果口径一致）
    dtype = torch.bfloat16 if use_gpu and "qwen" in args.model.lower() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model = model.to(device)
    model.eval()
    env = {
        "revision": getattr(getattr(model, "config", None), "_commit_hash", None) or "unknown",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
        "dtype": str(dtype),
        "hf_endpoint": os.environ.get("HF_ENDPOINT", "(huggingface.co)"),
    }

    cases = []
    for r in C._explore():
        tag = "short" if r["tag"].endswith("SHORT") else "long"
        cases.append((r["lang"], r["title"], tag, r["cover"], r["span_text"]))
    classes = {"ja": JA_CLASSES, "ru": RU_CLASSES, "de": DE_CLASSES, "fr": FR_CLASSES}
    for book in BOOKS:
        cfg, body, tokens, offsets = load_book(book, classes[book["lang"]])
        for tag in book["cases"]:
            message = SHORT if tag == "short" else LONG
            r = I.encode(body, tokens, offsets, message, cfg)
            cover_span = body[offsets[r["used"][0]][0]:offsets[r["used"][-1]][1]]
            cases.append((book["lang"], book["title"], tag, cover_span, r["span_text"]))

    if args.limit:
        cases = cases[: args.limit]

    rows = []
    for k, (lang, title, tag, cover, stego) in enumerate(cases, 1):
        cover_cut = tokenizer.decode(
            tokenizer(cover, truncation=True, max_length=BUDGET,
                      return_tensors="pt").input_ids[0], skip_special_tokens=True)
        stego_cut = tokenizer.decode(
            tokenizer(stego, truncation=True, max_length=BUDGET,
                      return_tensors="pt").input_ids[0], skip_special_tokens=True)
        c = perplexity(model, tokenizer, cover_cut, device)
        s = perplexity(model, tokenizer, stego_cut, device)
        rows.append([lang, title, tag, c, s])
        print("[%d/%d] %s %s cover=%.2f stego=%.2f ratio=%.4f"
              % (k, len(cases), lang, tag, c, s, s / c))

    langs = ["en", "zh", "ja", "ru", "de", "fr"]
    slug = os.path.basename(args.model.rstrip("/\\")).replace("/", "_")
    lines = []
    lines.append("# E28 神经语言模型困惑度检查（%s）" % args.model)
    lines.append("")
    lines.append("## 28.0 环境与复现")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| 模型 | %s（revision %s） |" % (args.model, env["revision"]))
    lines.append("| torch | %s |" % env["torch"])
    lines.append("| transformers | %s |" % env["transformers"])
    lines.append("| 设备 | %s |" % env["device"])
    lines.append("| 数值精度 | %s |" % env["dtype"])
    lines.append("| 下载镜像 | %s |" % env["hf_endpoint"])
    lines.append("| 确定性 | %s |" % ("float32 CPU 逐字节确定" if not use_gpu
                  else "GPU 确定性标志开启；浮点末位可能有 1e-4 级抖动，报告值取单次运行"))
    lines.append("")
    lines.append("固定窗口 1024 / 步长 512 的 teacher-forced NLL；每个文本取改动区间前 %d token"
                 "（cover/stego 同口径）。ratio = stego PPL / cover PPL。" % BUDGET)
    lines.append("")
    lines.append("## 28.1 逐例")
    lines.append("")
    lines.append("| 语言 | 作品 | 报文 | cover PPL | stego PPL | ratio |")
    lines.append("|---|---|---|---|---|---|")
    for lang, title, tag, c, s in rows:
        lines.append("| %s | %s | %s | %.6f | %.6f | %.6f |" % (lang, title, tag, c, s, s / c))
    lines.append("")
    lines.append("## 28.2 按语言汇总")
    lines.append("")
    lines.append("| 语言 | 用例数 | cover PPL | stego PPL | ratio |")
    lines.append("|---|---|---|---|---|")
    for lang in langs:
        sub = [r for r in rows if r[0] == lang]
        if not sub:
            continue
        n = len(sub)
        c = sum(r[3] for r in sub) / n
        s = sum(r[4] for r in sub) / n
        lines.append("| %s | %d | %.6f | %.6f | %.6f |" % (lang, n, c, s, s / c))
    lines.append("")
    lines.append("## 28.3 定位与边界")
    lines.append("")
    lines.append("- 本实验是**流畅度核验（fluency check）**，不是检测器评估：没有多文档分布对比、"
                 "没有决策阈值与误报率，不能据此声称“语言模型检测不到”。")
    lines.append("- 小模型或单一语种模型对 19 世纪公版文本与非英文语种可能域外（OOD）："
                 "cover 绝对困惑度偏高说明模型本就“读不懂”这些文本，弱检测器看不到扰动；"
                 "ratio 不受绝对水平影响。多语种大模型（如 Qwen）可缓解该问题。")
    lines.append("- 评分区间取改动区间前 %d token，编辑密度跨用例不等（长跨度用例的前 4096 token 只含"
                 "一小部分编辑，扰动被稀释），解读 ratio 时要考虑稀释效应。" % BUDGET)
    lines.append("- 等价替换只换词形、不动词序，神经 LM 看到的句法不变，预期 ratio 接近 1。")
    lines.append("- 德语 ratio 略小于 1 是真实效应：旧拼写现代化（daß→dass）后与模型训练分布"
                 "更接近，含密文本反而“更流畅”。")
    lines.append("")
    out = os.path.join(RES, "28_neural_lm_%s.md" % slug)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
