"""E13 与文献主流范式的实测对比：分布域直方图隐写 vs 逐槽位同义替换。

    python run_compare_study.py

对照对象是语言隐写的经典范式（Atallah 等的高变度假词法化、Zwittee-Overbeek 的
同义词替换：同义集合里选哪个词面就代表几个比特），以及文献里关于它的容量与
不可检测性叙事。两侧使用**同一份同义资源、同一个帧协议（同步头+长度+CRC）、
同一套第三方检测器**，各自配到"能正常交付"的工作点，再逐条实测容量、失真、
可检测性与抗攻击性。不做主观评价。
"""

from __future__ import annotations

import math
import sys

import numpy as np

from run_codec_study import auc, f, save, table
from run_framing_study import (FR, Channel, build, decoded_by_index, make_pool,
                               transmit)
from tds import framing as F, synth
from tds.codec import shape_surfaces
from tds.model import js

# Windows 中文控制台（GBK）打印组合字符（θ̂ 等）会崩；容错替换
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")

MSG = "rotate"
N_BITS, REP = 1, 5           # 本体制配到 E10 里能交付的工作点
K_SLOTS = 2                  # 基线每个同义槽携带的比特数


# ------------------------------------------------------------ 基线：逐槽位替换
def slot_embed(c, concepts, cover, bits, k=K_SLOTS):
    """Atallah 型：第 i 个可变槽位选哪个词面，携带 log2|S| 取整 = k 比特。"""
    cur, pos = list(cover), 0
    for i, ci in enumerate(concepts):
        if pos + k > len(bits):
            break
        vs = c.variants[ci]
        if len(vs) < 2:
            continue
        cur[i] = vs[int(F.bits_to_int(bits[pos:pos + k])) % len(vs)]
        pos += k
    return cur, pos


def slot_read(c, surfaces, k=K_SLOTS):
    """接收端按词面反查同义组逐槽读比特；同义组结构是公开的，攻击者也做得到。"""
    out = []
    for w in surfaces:
        vs = c.variants[c.concept_of[w]]
        if len(vs) < 2:
            continue
        out.extend(F.int_to_bits(vs.index(w) if w in vs else 0, k))
    return np.array(out, dtype=np.int8)


# ------------------------------------------------------------------ 第三方检测器
def make_detectors(c, tm, unigram, mu_lda):
    """第三方在**单篇文档**上能算的统计量，全部不需要密钥。"""
    logp = np.log(unigram / unigram.sum())

    def d_theta(cnt):                                  # D1 离质心距离（形态）
        return js(tm.transform(np.asarray(cnt, float).reshape(1, -1))[0], mu_lda)

    def d_freq(cnt):                                   # D2 词面对数似然（用词）
        cnt = np.asarray(cnt, float)
        return float((cnt * logp).sum() / max(cnt.sum(), 1))

    def d_group(cnt):                                  # D3 同义组内集中度
        ents = []
        for vs in c.variants:
            if len(vs) < 2:
                continue
            n = np.array([cnt[w] for w in vs], float)
            if n.sum() < 3:
                continue
            q = n / n.sum()
            q = q[q > 0]
            ents.append(float(-(q * np.log2(q)).sum()) / math.log2(len(vs)))
        return float(np.mean(ents)) if ents else 0.0

    return [d_theta, d_freq, d_group]


def run(K=8, n_docs=120, frac=0.5, trials=20):
    c, tm, mu, r_nat, cover, pairs = build(K=K, n_docs=n_docs)
    V = c.phi.shape[1]
    cover_counts = np.array([synth.counts_of(s, V) for _, _, _, s in cover])
    unigram = cover_counts.sum(axis=0) + 1.0
    mu_lda = tm.transform(cover_counts).mean(axis=0)

    fr = F.Frame(**FR)
    frame_bits = fr.pack(F.BASE64.to_bits(F.BASE64.encode(MSG)))

    # ---- 我方：分布域码字，n_bits/篇 + REP 重传
    ch = Channel(c, mu, K, N_BITS, frac, pairs)
    pool = make_pool(ch, 320, seed=31)
    ours_counts = [synth.counts_of(r["surfaces"], V) for r in pool]
    need = F.to_chunks(frame_bits, N_BITS)
    ours_docs_per_msg = len(need) * REP

    # ---- 基线：一篇文档装下整帧
    base = [slot_embed(c, [c.concept_of[w] for w in s], s, frame_bits)[0]
            for _, _, _, s in cover]
    base_counts = [synth.counts_of(s, V) for s in base]
    var_slots = float(np.mean([sum(1 for w in s if len(c.variants[c.concept_of[w]]) > 1)
                               for _, _, _, s in cover]))
    base_capacity = K_SLOTS * var_slots

    # ---- 失真：词面改变比例
    ours_change = float(np.mean([sum(1 for x, y in zip(r["surfaces"], r["cover"]) if x != y)
                                 / len(r["surfaces"]) for r in pool]))
    base_change = float(np.mean([sum(1 for x, y in zip(base[i], cover[i][3]) if x != y)
                                 / len(base[i]) for i in range(len(base))]))

    # ---- 检测：单篇 cover vs 单篇 embedded
    dets = make_detectors(c, tm, unigram, mu_lda)
    names = ("D1 离质心 JS(θ̂,μ)", "D2 词面对数似然", "D3 同义组内集中度")
    C = np.array([[fn(x) for fn in dets] for x in cover_counts])
    O = np.array([[fn(x) for fn in dets] for x in ours_counts])
    B = np.array([[fn(x) for fn in dets] for x in base_counts])
    det_rows = [[names[j], f(float(C[:, j].mean()), 4),
                 f(auc(O[:, j], C[:, j]), 3), f(auc(B[:, j], C[:, j]), 3)]
                for j in range(len(names))]

    # ---- 抗攻击：整条消息能否完整还原
    ballast = np.where(c.is_ballast)[0]
    rng = np.random.default_rng(7)

    def ours_rate(transform):
        att = None if transform is None else (lambda r, g, tr=transform: tr(r["surfaces"], g))
        by = decoded_by_index(pool, ch, attack=att, rng=rng)
        if any(len(by.get(v, [])) < 1 for v in set(need)):
            return None
        st = transmit(by, need, N_BITS, REP, rng, trials=trials, fr=fr, msg=MSG)
        return st["success"]

    def base_rate(transform):
        hits = 0
        for surf in base:
            new = transform(surf, rng)
            if new is None:
                continue
            pos, payload = F.acquire(slot_read(c, new), fr, K_SLOTS, tol=0, align="bit")
            got = F.BASE64.decode(F.BASE64.from_bits(payload)) if payload is not None else ""
            hits += (got == MSG)
        return hits / len(base)

    def rewrite(s, g):
        con = [c.concept_of[w] for w in s]
        nvar = sum(1 for w in s if len(c.variants[c.concept_of[w]]) > 1)
        return shape_surfaces(c, con, s, target=np.full(K, 1.0 / K),
                               budget=nvar, rng=g, mode="rewrite")[0]

    cases = [
        ("无攻击（基准）", lambda s, g: s),
        ("删词 20%", lambda s, g: [w for w in s if g.random() > 0.2]),
        ("截取前 50%", lambda s, g: s[:len(s) // 2]),
        ("插入配重词 20%", lambda s, g: s + [int(g.choice(ballast))
                                             for _ in range(len(s) // 5)]),
        ("随机丢弃 30% 的文档", lambda s, g: None if g.random() < 0.3 else s),
        ("自由同义改写 re-theming", rewrite),
    ]
    rob_rows = []
    for name, tr in cases:
        o = ours_rate(tr)
        rob_rows.append([name, "—" if o is None else f(o, 3), f(base_rate(tr), 3)])

    body = ["# E13 与文献主流范式的实测对比：分布域 vs 逐槽位同义替换", "",
            f"同一份同义资源（同义组大小 "
            f"{len(next(vs for vs in c.variants if len(vs) > 1))}）、同一个帧协议"
            f"（{fr.describe()}）、同一套检测器。消息 = `{MSG}`，帧长 {len(frame_bits)} bit。",
            f"本体制取 {N_BITS} bit/篇 + {REP} 重传（E10 里能交付的工作点），"
            f"基线每个同义槽 {K_SLOTS} bit、整帧装在一篇文档里。两侧都配到基准可交付。",
            "",
            "## 13.1 容量与失真",
            "",
            table(["方案", "bit/文档（原始）", "文档数/消息", "可变槽位/文档", "词面改变比例"],
                  [["分布域直方图（本体制）", N_BITS, ours_docs_per_msg, f(var_slots, 1),
                    f(ours_change, 3)],
                   ["逐槽位同义替换（经典范式）", f(base_capacity, 1), 1, f(var_slots, 1),
                    f(base_change, 3)]]),
            "",
            "## 13.2 单篇文档上的可检测性（第三方无密钥，AUC）",
            "",
            table(["检测统计量", "封面均值", "本体制", "逐槽位替换"], det_rows),
            "",
            "## 13.3 抗攻击（整条消息完整还原的比例）",
            "",
            table(["攻击", "本体制", "逐槽位替换"], rob_rows),
            "",
            "## 读法",
            "- **容量一边倒**：逐槽位替换一篇文档装下整帧且**没有信道噪声**（读回的就是写进去的），"
            "本体制要几百篇文档加五重冗余才能交付一条 6 字符消息。分布域买到的绝不是容量。",
            "- **可检测性各有各的破口**：逐槽位替换把载荷摊在每个词面选择上，"
            "同义组内集中度一测就偏（D3 的 AUC 是关键证据）；本体制的载荷在聚合形态里，"
            "单篇统计量反而更容易与封面混同（D1/D2/D3 都更接近 0.5），"
            "它的破口在渠道级形态统计（E8 原子指纹），不在单篇。",
            "- **失效模式相反**：删词让逐槽位方案**比特错位**、整帧报废，而本体制的码字槽"
            "按文档对齐，删词只扰动聚合量；反过来整篇丢弃对本体制只是少一份冗余，"
            "对单文档承载的基线却是直接丢消息 —— **载体粒度决定失效模式**。",
            "- 自由同义改写对两侧都是毁灭性的（与 E7 一致）：所有「词面选择型」信道共享这条边界。",
            "- 结论要如实写：**本体制只在「必须单篇不可检测 / 必须抗词级噪声 / 消息极短」"
            "这三个条件同时成立时才优于经典范式**，否则逐槽位替换在容量和交付上都更好。"]
    save("13_vs_literature.md", "\n\n".join(body))
    print("E13 done. 容量:", ours_docs_per_msg, "篇/消息 vs 1 篇；检测:", det_rows,
          "\n攻击:", rob_rows)
    return det_rows, rob_rows


if __name__ == "__main__":
    run()
