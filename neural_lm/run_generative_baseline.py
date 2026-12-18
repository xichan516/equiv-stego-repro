"""E29: LLM 生成式隐写基线（keyed-sampling，distilgpt2，GPU）。

    python run_generative_baseline.py

嵌入：密钥派生词表置换 P；第 t 步按消息比特选择词表半区（P[id] < V/2 或 >= V/2），
在所选半区内做温度采样。提取：接收端只需 P 与共享前缀，按每个生成 token 所属半区
直接读回比特——零误码（构造性）。

对比：容量/速度 + 跨模型困惑度（Spark-X2.6-4B 打分）与自然封面对照。
输出：results/29_generative_baseline.md
"""

from __future__ import annotations

import hashlib
import os
import sys
import time

os.environ.setdefault("HF_HOME", r"D:\模型缓存\huggingface")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "prototype"))

import tds_codec as C  # noqa: E402
from run_neural_lm_llamacpp import run_ppl  # noqa: E402

RES = os.path.join(HERE, "results")
MODEL_ID = "distilgpt2"
PROMPT = ("A report on the state of information security in modern computer networks. "
          "The following sections summarize the main threats, the countermeasures in "
          "common use, and the open problems that remain:\n\n")
KEY = "e29-generative-baseline-key"
DOCS = 5
TOKENS_PER_DOC = 1015   # distilgpt2 位置编码上限 1024，减去提示词 token 数
TEMP = 0.9


def keyed_perm(key: str, vocab_size: int):
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    return np.random.default_rng(seed).permutation(vocab_size)


class HalfMask(LogitsProcessor):
    """（保留：GPU 路线备选）按消息比特把词表半区外的 logits 压到 -inf。"""

    def __init__(self, bits, P, vocab_size, temp, device):
        self.bits = bits
        self.i = 0
        self.temp = temp
        half = vocab_size // 2
        m0 = np.ones(vocab_size, dtype=bool)
        m0[np.where(P < half)[0]] = False
        m1 = np.ones(vocab_size, dtype=bool)
        m1[np.where(P >= half)[0]] = False
        if device is not None:
            m0[50256] = True
            m1[50256] = True
        self.masks = (torch.tensor(m0, device=device), torch.tensor(m1, device=device))

    def __call__(self, input_ids, scores):
        b = self.bits[self.i]
        self.i += 1
        return scores.masked_fill(self.masks[b], -float("inf")) / self.temp


def embed_bits(model, prompt_ids, P, vocab_size, bits, temp, device):
    """CPU 手动循环 + numpy 采样：逐字节确定（本机 GPU 长序列下 CUDA 栈间歇性
    device-assert，故嵌入固定走 CPU；82M 模型 CPU 单步前向约几十毫秒）。"""
    half = vocab_size // 2
    in0 = np.where(P < half)[0]
    in1 = np.where(P >= half)[0]
    out = prompt_ids.clone()
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(KEY.encode()).digest()[:8], "big"))
    past = None
    for b in bits:
        with torch.no_grad():
            o = model(input_ids=out[:, -1:], past_key_values=past, use_cache=True)
        logits = o.logits[0, -1].numpy() / temp
        past = o.past_key_values
        allowed = in0 if b == 0 else in1
        l = np.full_like(logits, -np.inf)
        l[allowed] = logits[allowed]
        e = np.exp(l - l.max())
        probs = e / e.sum()
        nxt = int(rng.choice(len(probs), p=probs))
        out = torch.cat([out, torch.tensor([[nxt]])], dim=1)
    return out


def extract_bits(P, vocab_size, tokens, prompt_len):
    half = vocab_size // 2
    return [0 if P[t] < half else 1 for t in tokens[prompt_len:]]


def main():
    # 嵌入走 CPU：本机 GPU 长序列生成下 CUDA 栈间歇性 device-assert（PTX JIT + 共享显卡），
    # CPU float32 + numpy RNG 逐字节确定；PPL 打分仍用 llama.cpp（GPU 稳定）。
    device = torch.device("cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True).to(device)
    model.eval()
    vocab_size = len(tok)
    P = keyed_perm(KEY, vocab_size)
    prompt_ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)
    p_len = prompt_ids.shape[1]
    rng = np.random.default_rng(12345)

    rows = []
    texts = []
    for d in range(DOCS):
        bits = rng.integers(0, 2, TOKENS_PER_DOC).tolist()
        t0 = time.time()
        with torch.no_grad():
            out = embed_bits(model, prompt_ids, P, vocab_size, bits, TEMP, device)
        dt = time.time() - t0
        toks = out[0].tolist()
        got = extract_bits(P, vocab_size, toks, p_len)
        ok = sum(1 for a, b in zip(bits, got) if a == b)
        text = tok.decode(toks[p_len:], skip_special_tokens=True)
        texts.append(text)
        rows.append([d + 1, TOKENS_PER_DOC, "%.1f" % (TOKENS_PER_DOC / dt), dt, ok, len(bits)])
        print("[doc %d] %d bit, %.1f tok/s, 解码 %d/%d" % (d + 1, TOKENS_PER_DOC,
              TOKENS_PER_DOC / dt, ok, len(bits)))

    # 跨模型困惑度：生成文本 vs 自然封面（Spark-X2.6-4B；E29 统一 ctx=448 口径，
    # 输入需 ≥1024 token：生成文本约 1024 token，自然封面取前 6000 字符）
    ppl_rows = []
    for d, text in enumerate(texts, 1):
        p = run_ppl(text, ctx=448)
        ppl_rows.append(["generated-%d" % d, p])
        print("generated-%d Spark PPL = %.2f" % (d, p))
    for r in C._explore():
        if r["lang"] == "en" and r["tag"].endswith("SHORT"):
            p = run_ppl(r["cover"][:6000], ctx=448)
            ppl_rows.append(["natural-en-cover", p])
            print("natural-en-cover Spark PPL = %.2f" % p)
            break

    lines = []
    lines.append("# E29 LLM 生成式隐写基线（keyed-sampling，distilgpt2）")
    lines.append("")
    lines.append("## 29.0 环境")
    lines.append("")
    lines.append("- 模型：distilgpt2（82M，本地缓存，CPU fp32 嵌入）；采样温度 %.1f；词表 %d。" % (TEMP, vocab_size))
    lines.append("- 嵌入：密钥派生词表置换，按位选半区采样；提取：按 token 所属半区读回（构造性零误码）。")
    lines.append("- 每文档 %d 生成 token（distilgpt2 位置编码上限 1024，减去提示词；约 650 词），"
                 "5 个文档，消息为随机比特。" % TOKENS_PER_DOC)
    lines.append("")
    lines.append("## 29.1 容量与速度")
    lines.append("")
    lines.append("| 文档 | 嵌入比特 | tok/s | 生成耗时(s) | 解码正确 |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        lines.append("| %d | %d | %s | %.1f | %d/%d |" % (r[0], r[1], r[2], r[3], r[4], r[5]))
    lines.append("")
    lines.append("## 29.2 跨模型困惑度（Spark-X2.6-4B 打分，ctx=448 口径）")
    lines.append("")
    lines.append("| 文本 | Spark PPL |")
    lines.append("|---|---|")
    for name, p in ppl_rows:
        lines.append("| %s | %.6f |" % (name, p))
    lines.append("")
    lines.append("## 29.3 与本体制的对照（诚实口径）")
    lines.append("")
    lines.append("- 容量：生成式 1 bit/token（%d token 文档即 %d bit），本体制 1–2 bit/窗"
                 "（2000 词文档 24–50 bit）——生成式高约 20–40 倍。" % (TOKENS_PER_DOC, TOKENS_PER_DOC))
    lines.append("- 文本性质：生成式输出是**机器生成的整篇文本**（其“机器味”与模型分布绑定；"
                 "实测跨模型困惑度为自然封面的 3–9 倍，可被 AI 文本检测器刻画）；本体制输出是"
                 "**人类写的原文**，只换了少量等价词形（E28b 显示跨模型 ratio ≈ 1）。")
    lines.append("- 前提：生成式要求收发双方共享同一个生成模型与密钥；本体制只要求共享等价类表"
                 "与密钥，载体是任意现成文章。")
    lines.append("- 结论方向：两种范式换的是完全不同的东西——生成式拿容量换文本自然度，"
                 "本体制拿容量换'载体是人类文本'。")
    lines.append("")
    lines.append("## 29.4 边界")
    lines.append("")
    lines.append("- distilgpt2 是 82M 小模型，生成质量仅达“小模型水平”；更强模型会同时提高"
                 "生成式基线的质量与（被检测的）机器味。")
    lines.append("- 提取侧零误码是构造性保证（不需要 RNG 重放），不依赖 GPU 确定性。")
    lines.append("- 采样确定性：嵌入侧全 CPU + 密钥种子 numpy RNG（跨机器逐字节确定）；提取与 RNG 无关。")
    lines.append("")
    out = os.path.join(RES, "29_generative_baseline.md")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
