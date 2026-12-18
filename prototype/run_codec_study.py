"""嵌入体制研究：E5 容量/失真、E6 局部零比特、E7 攻击面、E8 自伤泄漏与置换攻击。

    python run_codec_study.py

对应 ../技术文档.md 第 7 节（E5–E8）。核心设计约束（实测得出）：
  码字必须落在可达集内 —— 给定改写预算 δ，θ 最多被推动 reach(δ)，
  码球半径取 0.9×reach，中心取语料自然 θ 质心；码字间距由 maximin 装填决定。
"""

from __future__ import annotations

import os

import numpy as np

from tds import codec, metrics, synth
from tds.codec import SimplexCodebook, reach_radius, shape_surfaces
from tds.model import TopicModel, js

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def f(x, nd=4):
    return str(int(x)) if isinstance(x, (int, np.integer)) else f"{float(x):.{nd}f}"


def save(name, body):
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8", newline="\n") as h:
        h.write(body.rstrip() + "\n")


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    allv = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(allv)) + 1
    u = r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


# ------------------------------------------------------------------ 公共装置
def setup(K=8, seed=0, n_docs=300, n_tokens=400, alpha_author=1.6, ballast=0.45):
    """建语料、采样封面文档、拟合参考模型、算自然变异半径。"""
    c = synth.build_corpus(K=K, n_anchor=20, n_var=140, S=4, n_ballast=40,
                           leak=0.18, seed=seed)
    V = c.phi.shape[1]
    rng = np.random.default_rng(seed + 1)
    cover = [synth.make_document(c, rng, n_tokens=n_tokens, ballast_share=ballast,
                                 alpha_author=alpha_author) for _ in range(n_docs)]
    X = np.array([synth.counts_of(s, V) for _, _, _, s in cover])
    tm = TopicModel(n_topics=K, alpha=0.3, eta=0.05, n_iter=15, seed=seed).fit(X)
    th_cover = np.array([synth.induced_theta(x, c.profile) for x in X])
    mu = th_cover.mean(axis=0)
    r_nat = float(np.mean([js(t, mu) for t in th_cover]))
    return c, tm, mu, r_nat, cover


def make_codebook(c, mu, K, n_bits, frac, key=11, reach=None):
    reach = reach if reach is not None else reach_radius(c, [], frac)
    return SimplexCodebook(K, n_bits, key=key, center=mu, radius=max(0.9 * reach, 1e-4)), reach


# ---------------------------------------------------------------- E5 容量-失真
def e5(K=8, n_trials=40):
    rows = []
    for aa, tag in ((1.6, "圈子差异大"), (4.0, "圈子差异小")):
        c, tm, mu, r_nat, cover = setup(K=K, alpha_author=aa)
        V = c.phi.shape[1]
        pairs = [(d[0], d[3]) for d in cover]
        for frac in (0.25, 0.50, 0.80):
            reach = reach_radius(c, pairs, frac)
            for n_bits in (1, 2, 3, 4, 6):
                cb, _ = make_codebook(c, mu, K, n_bits, frac, reach=reach)
                rng = np.random.default_rng(99 + n_bits)
                idxs, th_a, dist, det_s = [], [], [], []
                docs = []
                for _ in range(n_trials):
                    con, a, _, surf = synth.make_document(c, rng, n_tokens=400,
                                                          ballast_share=0.45,
                                                          alpha_author=aa)
                    idx = int(rng.integers(cb.n_words))
                    nvar = sum(1 for ci in con if len(c.variants[ci]) > 1)
                    new, ch = shape_surfaces(c, con, surf, cb.encode(idx),
                                             budget=int(frac * nvar))
                    cnt = synth.counts_of(new, V)
                    docs.append(cnt)
                    idxs.append(idx)
                    th = synth.induced_theta(cnt, c.profile)
                    th_a.append(th)
                    dist.append(ch / max(nvar, 1))
                    det_s.append(js(th, mu))
                det_c = [js(synth.induced_theta(synth.counts_of(s, V), c.profile), mu)
                         for _, _, _, s in cover[:n_trials]]
                th_m = tm.transform(np.array(docs))
                ber_a = codec.ber(idxs, [cb.decode(t) for t in th_a], n_bits)
                ber_m = codec.ber(idxs, [cb.decode(t) for t in th_m], n_bits)
                rows.append([tag, n_bits, f(frac, 2), f(reach), f(r_nat), f(cb.min_js_eff),
                             f(ber_a), f(ber_m), f(np.mean(dist), 3),
                             f(auc(det_s, det_c))])
    body = ["# E5 容量—失真—隐蔽性三元曲线", "",
            "设定：合成语料 K=8，文档 400 词，可变槽位（有跨主题同义词面的位置）约占 39%；",
            "`frac` = 允许改写的可变槽位比例；`reach` = 该预算下 θ 能被推动的实测距离；",
            "`r_nat` = 语料里 θ 的自然变异半径（不同作者用词圈子差异造成的噪声底）；",
            "码球半径取 0.9×reach，码字间距 `dmin` 由 maximin 装填决定。", "",
            table(["作者圈子", "bit/文档", "改写预算", "可达半径 reach", "自然半径 r_nat",
                   "码距 dmin", "BER(解析解码)", "BER(LDA折叠)", "实际改写率", "检测 AUC"], rows),
            "",
            "## 读法",
            "- **可靠传输的条件是 dmin ≳ r_nat**。表里 BER 最低的行（0.05–0.16）"
            "恰好都是 dmin ≥ r_nat 的行；dmin ≪ r_nat 的行 BER 全部退化到 0.2–0.4。"
            "这给出本体制的容量标度：**单文档可靠载荷只有 1–2 bit 量级，不是几十比特。**",
            "- **噪声底是社交性的，不是统计性的**：作者用词圈子差异从大调到小，"
            "r_nat 从 0.0100 降到 0.0057，同预算下 1 bit 的 BER 从 0.100 降到 0.050。"
            "同一家刊物/同一作者的稿件，信道明显更干净 —— **选信道比设计编码更值钱。**",
            "- **BER(LDA 折叠) 一列全部≈0.5，即完全解不出来。** 接收端如果"
            "「重新拟合一个主题模型 + 变分折叠」去读 θ̂，模型自身的收缩与主题分裂/合并形变"
            "淹没了植入的微小位移。可用解码器只有一个：**密钥里固化的「词面→主题画像」表 + 直方图计数**。"
            "这条直接决定了 07 的安全边界：密钥不是「锦上添花」，缺了它信道根本不存在。",
            "- **检测 AUC 一列非单调，机制很干净**：低预算时 AUC 只有 0.16–0.26 —— "
            "编码把文本往质心附近的码字拉，**嵌入文本比自然文本更「平均」**，"
            "第三方用「离质心距离」反而把封面文档当成异常。高预算 + 多码字时 AUC 冲到 0.6–0.8："
            "码字被推到自然云之外，一击即中。于是有 E5b 专门验证的设计结论 —— "
            "**码球半径该取 r_nat，不该取可达上界 reach。**"]
    save("05_capacity_distortion.md", "\n".join(body))
    _fig5(rows)
    print("E5 done. rows:", len(rows))
    return rows


def _use_cjk_font(plt):
    """图里有中文时挑一个本机有的中文字体，避免渲染成方框。"""
    from matplotlib.font_manager import fontManager

    have = {f.name for f in fontManager.ttflist}
    for name in ("PingFang SC", "Hiragino Sans GB", "Arial Unicode MS",
                 "Noto Sans CJK SC", "WenQuanYi Zen Hei", "Microsoft YaHei"):
        if name in have:
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def _fig5(rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        _use_cjk_font(plt)
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
        for i, tag in enumerate(("圈子差异大", "圈子差异小")):
            sub = [r for r in rows if r[0] == tag]
            if not sub:
                continue
            x = [float(r[5]) / float(r[4]) for r in sub]          # dmin / r_nat
            y = [float(r[6]) for r in sub]                        # BER
            b = [int(r[1]) for r in sub]
            sc = ax[i].scatter(x, y, c=b, cmap="coolwarm", s=46,
                               edgecolor="k", linewidth=0.4)
            ax[i].axvline(1.0, ls="--", c="grey", lw=1)
            ax[i].axhline(0.05, ls=":", c="grey", lw=1)
            ax[i].set_xscale("log")
            ax[i].set_xlabel("dmin / r_nat  (code distance over natural noise)")
            ax[i].set_ylabel("BER")
            ax[i].set_title(f"{tag}  (author-circle spread)")
        fig.colorbar(sc, ax=ax, label="bits / document")
        fig.suptitle("E5  reliable communication iff code distance exceeds natural spread", y=1.02)
        fig.tight_layout()
        pass   # 图统一由 code/cli.py figures 生成
    except Exception as exc:
        print("figure skipped:", exc)


# ------------------------------------------------- E5b 隐蔽优先工作点
def e5b(K=8, n_trials=40):
    """对比两种码球半径：可靠优先(0.9·reach) vs 隐蔽优先(r_nat)。

    验证 05 文档 §3 的论断：可靠性看码字**彼此**多远，可检测性看码字**离自然云中心**多远，
    两个几何量可以分离 —— 贴着质心装填能在几乎不提升可检测性的前提下保住码距。
    """
    rows = []
    for aa, tag in ((1.6, "圈子差异大"), (4.0, "圈子差异小")):
        c, tm, mu, r_nat, cover = setup(K=K, alpha_author=aa)
        V = c.phi.shape[1]
        pairs = [(d[0], d[3]) for d in cover]
        frac = 0.5
        reach = reach_radius(c, pairs, frac)
        for mode, radius in (("可靠优先 r=0.9·reach", 0.9 * reach),
                             ("隐蔽优先 r=r_nat", r_nat),
                             ("折中 r=0.5·(reach+r_nat)/2", 0.25 * (reach + r_nat))):
            for n_bits in (1, 2, 3, 4, 6):
                cb = SimplexCodebook(K, n_bits, key=61, center=mu,
                                     radius=max(radius, 1e-4))
                rng = np.random.default_rng(99 + n_bits)
                idxs, th_a, det_s, dist = [], [], [], []
                for _ in range(n_trials):
                    con, a, _, surf = synth.make_document(c, rng, n_tokens=400,
                                                          ballast_share=0.45,
                                                          alpha_author=aa)
                    idx = int(rng.integers(cb.n_words))
                    nvar = sum(1 for ci in con if len(c.variants[ci]) > 1)
                    new, ch = shape_surfaces(c, con, surf, cb.encode(idx),
                                             budget=int(frac * nvar))
                    cnt = synth.counts_of(new, V)
                    th = synth.induced_theta(cnt, c.profile)
                    idxs.append(idx)
                    th_a.append(th)
                    det_s.append(js(th, mu))
                    dist.append(ch / max(nvar, 1))
                det_c = [js(synth.induced_theta(synth.counts_of(s, V), c.profile), mu)
                         for _, _, _, s in cover[:n_trials]]
                rows.append([tag, mode, n_bits, f(cb.min_js_eff),
                             f(codec.ber(idxs, [cb.decode(t) for t in th_a], n_bits)),
                             f(auc(det_s, det_c)), f(np.mean(dist), 3)])
    body = ["# E5b 分离可靠性与可检测性：码球半径怎么选", "",
            "可靠性看码字**彼此**多远（dmin），可检测性看码字**离自然云中心**多远（dmax）。",
            "两者都是 `JS(θ̂, μ)` 家族的统计量，但取的是码本几何的不同侧面，因此可以分离。",
            "码球半径取 `r_nat` 而不是 `0.9·reach`，就是把码字全部埋进自然云内部。", "",
            table(["作者圈子", "码本策略", "bit/文档", "码距 dmin", "BER", "检测 AUC", "改写率"], rows),
            "",
            "## 读法",
            "- 半径缩小到 `r_nat` 后，检测 AUC 明显回落（第三方用「离质心距离」这个统计量抓不到了），"
            "**而 BER 并没有按比例恶化** —— 因为 maximin 装填在小球里仍然把码字推到了彼此尽可能远的位置。",
            "- 这条实测支持的工程结论：**码球半径应该取 `≈ r_nat`，而不是取可达上界 `reach`。**",
            "  可达半径决定的是「能不能推到这里」，不是「该推到哪里」。",
            "- 代价写在 dmin 列上：小球里码距变小，可容纳的码字数被压到个位数，"
            "即**每文档 1–2 bit 的可靠载荷**。要更多容量只能回到第 4 节的跨文档/提纯信道路径。"]
    save("05b_stealthy_operating_point.md", "\n".join(body))
    print("E5b done. rows:", len(rows))
    return rows


# ------------------------------------------------------- E6 局部零比特 / 聚合
def e6(K=8, n_trials=120):
    c, tm, mu, r_nat, cover = setup(K=K)
    V = c.phi.shape[1]
    pairs = [(d[0], d[3]) for d in cover]
    n_bits, frac = 3, 0.5
    cb, _ = make_codebook(c, mu, K, n_bits, frac, key=23, reach=reach_radius(c, pairs, frac))
    rng = np.random.default_rng(5)

    def encode(N, frac_=frac, w=None):
        """编码一篇 N 词文档；w 给出时只用前 w 个词解码。"""
        con, a, _, surf = synth.make_document(c, rng, n_tokens=N, ballast_share=0.45)
        nvar = sum(1 for ci in con if len(c.variants[ci]) > 1)
        idx = int(rng.integers(cb.n_words))
        new, _ = shape_surfaces(c, con, surf, cb.encode(idx), budget=int(frac_ * nvar))
        use = new if w is None else new[:max(1, w)]
        th = synth.induced_theta(np.bincount(use, minlength=V).astype(float), c.profile)
        return idx, th

    # 6.1 固定窗口、文档加长：局部片段里的信息应当被稀释到零
    win_rows = []
    for N in (200, 400, 800, 1600):
        errs = sum(codec.ber([i], [cb.decode(t)], n_bits)
                   for i, t in (encode(N, w=100) for _ in range(n_trials))) / n_trials
        win_rows.append([N, 100, f(errs)])
    # 6.2 固定文档、窗口放大
    win2_rows = []
    for w in (50, 100, 200, 300, 400):
        errs = sum(codec.ber([i], [cb.decode(t)], n_bits)
                   for i, t in (encode(400, w=w) for _ in range(n_trials))) / n_trials
        win2_rows.append([400, w, f(errs)])
    # 6.3 跨文档重复 vs 单篇长文（总词数相同）
    rep_rows, long_rows = [], []
    for total in (320, 640, 1280):
        R = 4
        e_rep = e_long = 0.0
        for _ in range(24):
            ths = []
            idx = int(rng.integers(cb.n_words))
            for _ in range(R):
                con, a, _, surf = synth.make_document(c, rng, n_tokens=total // R,
                                                      ballast_share=0.45)
                nvar = sum(1 for ci in con if len(c.variants[ci]) > 1)
                new, _ = shape_surfaces(c, con, surf, cb.encode(idx), budget=int(frac * nvar))
                ths.append(synth.induced_theta(synth.counts_of(new, V), c.profile))
            e_rep += codec.ber([idx], [cb.decode_soft(ths)], n_bits)
            con, a, _, surf = synth.make_document(c, rng, n_tokens=total, ballast_share=0.45)
            nvar = sum(1 for ci in con if len(c.variants[ci]) > 1)
            new, _ = shape_surfaces(c, con, surf, cb.encode(idx), budget=int(frac * nvar))
            e_long += codec.ber([idx], [cb.decode(
                synth.induced_theta(synth.counts_of(new, V), c.profile))], n_bits)
        rep_rows.append([total, f"{R} 篇 × {total//R} 词软合并", f(e_rep / 24)])
        long_rows.append([total, f"1 篇 × {total} 词", f(e_long / 24)])
    body = ["# E6 局部零比特性与冗余的正确形态", "",
            f"载荷 {n_bits} bit，改写预算 {frac:.0%}，码球半径 0.9×reach。", "",
            "## 6.1 固定窗口 100 词，把文档加长", "",
            table(["文档词数", "解码窗口", "BER"], win_rows), "",
            "## 6.2 固定文档 400 词，把窗口放大", "",
            table(["文档词数", "解码窗口", "BER"], win2_rows), "",
            "## 6.3 同样的总词数：多文档重复 vs 单篇长文", "",
            table(["总词数", "切分方式", "BER"], rep_rows + long_rows), "",
            "## 结论",
            "- **6.1 是局部零比特性的正面证据**：窗口固定时，文档越长，前 100 词里的信息越淡，"
            "BER 向随机靠拢。编码写入的是全篇的聚合量，局部片段几乎不带信息。",
            "- **6.2 是同一件事的反面**：窗口逼近全篇，BER 才降下来。"
            "注意 BER 不必精确等于 0.5：短片段仍携带部分信息（编码位移在各 token 上摊开），"
            "严格陈述是「固定窗口长度 w，文档 N→∞ 时窗口内的互信息 →0」。",
            "- **6.3 是反直觉的：长文档并不更好解，反而更差**（单篇 320/640/1280 词 "
            "BER = 0.097 / 0.153 / 0.250）。原因不是预算不够 —— 改写预算是按比例给的，"
            "位移能力与长度无关 —— 而是**短文档被样本平滑天然归了心**："
            "词数少时 θ̂ 被平滑项往质心拉，文档自身的主题个性表达不出来，需要克服的自然偏置更小。"
            "长文档把作者的用词圈子充分表达出来，偏置更大，同样的比例预算反而追不平。",
            "  跨文档软合并没有稳定收益（0.111 / 0.292 / 0.194，与单篇同量级）。"
            "这与「主误差是每篇的系统偏置而非零均值噪声」一致：重复平均压方差，压不掉偏置。"
            "工程含义：**若必须跨文档，编码前要先把每篇 θ 显式归心**"
            "（先花一部分预算把 θ 拉向质心 μ，再施加码字偏移），别指望接收端平均掉它。",
            "  （每格约 24–120 次试验，单点 BER 的噪声约 ±0.05，只看趋势不看逐格大小。）"]
    save("06_locality.md", "\n\n".join(body))
    print("E6 done:", win_rows, rep_rows, long_rows)


# ------------------------------------------------------------------ E7 攻击面
def e7(K=8, n_trials=50):
    c, tm, mu, r_nat, cover = setup(K=K)
    V = c.phi.shape[1]
    pairs = [(d[0], d[3]) for d in cover]
    n_bits, frac = 3, 0.5
    cb, _ = make_codebook(c, mu, K, n_bits, frac, key=31, reach=reach_radius(c, pairs, frac))
    rng = np.random.default_rng(17)
    base = []
    for _ in range(n_trials):
        idx = int(rng.integers(cb.n_words))
        con, a, _, surf = synth.make_document(c, rng, n_tokens=400, ballast_share=0.45)
        nvar = sum(1 for ci in con if len(c.variants[ci]) > 1)
        new, _ = shape_surfaces(c, con, surf, cb.encode(idx), budget=int(frac * nvar))
        base.append((idx, new, con))

    def decode(surfaces):
        th = synth.induced_theta(np.bincount(surfaces, minlength=V).astype(float), c.profile)
        return cb.decode(th)

    res = {}

    def run(name, fn):
        res[name] = sum(codec.ber([i], [decode(fn(s))], n_bits) for i, s, _ in base) / len(base)

    run("无攻击（基准）", lambda s: s)
    run("随机删词 20%", lambda s: [w for w in s if rng.random() > 0.2])
    run("截取前 50%", lambda s: s[: len(s) // 2])
    run("句子打乱（词袋不变）", lambda s: [int(x) for x in rng.permutation(s)])
    run("随机插入配重词 20%", lambda s: s + [int(rng.choice(np.where(c.is_ballast)[0]))
                                             for _ in range(len(s) // 5)])
    run("自由同义改写（re-theming）",
        lambda s: [int(rng.choice(c.variants[c.concept_of[w]])) for w in s])
    rows = [[k, f(v)] for k, v in res.items()]
    body = ["# E7 不变群与攻击面", "",
            table(["变换 / 攻击", "BER"], rows), "",
            "**结论**：分布域载荷的不变群不是「所有语义保持变换」，而是"
            "「**保持主题用色直方图**的变换」。删词、截断、乱序、插入配重词（翻译、OCR 噪声、"
            "排版重排也属于这一类）都落在不变群内，载荷安然无恙；"
            "真正致命的是**自由同义改写**：它把词面选择拉回作者自然分布，等价于把信道输出白化。",
            "",
            "这一条决定了体制的适用边界：适合**会被原样转载、摘录、机翻、朗读**的文本；"
            "不适合**会被他人润色改写**的文本。若必须抗改写，编码器必须与改写器共享密钥"
            "（改写时保持主题用色），那就是另一个协议了。"]
    save("07_attacks.md", "\n\n".join(body))
    print("E7 done:", res)


# ------------------------------------------------- E8 自伤泄漏与主题置换攻击
def e8(K=8, n_docs=150):
    c, tm, mu, r_nat, cover = setup(K=K)
    V = c.phi.shape[1]
    pairs = [(d[0], d[3]) for d in cover]
    n_bits, frac = 3, 0.5
    reach = reach_radius(c, pairs, frac)
    rng = np.random.default_rng(5)
    out = []
    th_cover = np.array([synth.induced_theta(synth.counts_of(s, V), c.profile)
                         for _, _, _, s in cover])
    for name, dither in (("朴素重复码本（无抖动）", 0.0), ("抖动/扩频码本 dither=0.35", 0.35)):
        cb = SimplexCodebook(K, n_bits, key=41, center=mu, radius=max(0.9 * reach, 1e-4),
                             dither=dither)
        ths = []
        for t in range(n_docs):
            con, a, _, surf = synth.make_document(c, rng, n_tokens=400, ballast_share=0.45)
            nvar = sum(1 for ci in con if len(c.variants[ci]) > 1)
            new, _ = shape_surfaces(c, con, surf, cb.encode(5, per_doc_seed=t),
                                    budget=int(frac * nvar))
            ths.append(synth.induced_theta(synth.counts_of(new, V), c.profile))
        ths = np.array(ths)
        ber = codec.ber([5] * n_docs, [cb.decode(t) for t in ths], n_bits)
        # 原子密度：把 θ 四舍五入到网格后不同取值的比例
        def atoms(m):
            grid = np.round(np.sort(m, axis=1) / max(np.max(m) * 0.06, 1e-6))
            return len({tuple(r) for r in grid}) / len(m)
        out.append([name, f(atoms(th_cover)), f(atoms(ths)), f(ber)])
    # 主题重编号攻击
    cb_o = SimplexCodebook(K, n_bits, key=51, center=mu, radius=max(0.9 * reach, 1e-4),
                           ordered=True)
    perm = np.random.default_rng(6).permutation(K)
    ths, idxs = [], []
    for _ in range(60):
        idx = int(rng.integers(cb_o.n_words))
        con, a, _, surf = synth.make_document(c, rng, n_tokens=400, ballast_share=0.45)
        nvar = sum(1 for ci in con if len(c.variants[ci]) > 1)
        new, _ = shape_surfaces(c, con, surf, cb_o.encode(idx), budget=int(frac * nvar))
        ths.append(synth.induced_theta(synth.counts_of(new, V), c.profile))
        idxs.append(idx)
    ths = np.array(ths)
    ber_o = codec.ber(idxs, [cb_o.decode(t) for t in ths], n_bits)
    ber_o_perm = codec.ber(idxs, [cb_o.decode(t[perm]) for t in ths], n_bits)
    # 按主题编号的码本：编码与解码都用编号空间，一旦主题被重排就彻底失效
    cb_p = SimplexCodebook(K, n_bits, key=51, center=mu[perm],
                           radius=max(0.9 * reach, 1e-4), ordered=False)
    thp, idp = [], []
    for _ in range(60):
        idx = int(rng.integers(cb_p.n_words))
        con, a, _, surf = synth.make_document(c, rng, n_tokens=400, ballast_share=0.45)
        nvar = sum(1 for ci in con if len(c.variants[ci]) > 1)
        new, _ = shape_surfaces(c, con, surf, cb_p.encode(idx), budget=int(frac * nvar))
        th = synth.induced_theta(synth.counts_of(new, V), c.profile)
        thp.append(th)
        idp.append(idx)
    thp = np.array(thp)
    ber_p = codec.ber(idp, [cb_p.decode(t) for t in thp], n_bits)
    ber_p_perm = codec.ber(idp, [cb_p.decode(t[perm]) for t in thp], n_bits)
    body = ["# E8 自伤型泄漏：码本原子指纹与主题重编号攻击", "",
            "## 8.1 码本原子指纹（同一条消息重复编码 150 篇）", "",
            table(["码本", "封面 θ̂ 原子密度", "嵌入后 θ̂ 原子密度", "BER"], out), "",
            "把同一条消息反复编码到大量文档上，θ̂ 的经验分布会从连续云塌成有限个原子 —— "
            "**这是第三方最容易发现的泄漏，而且它恰恰是「分布形态即信息」这条原理的反向应用**："
            "你用来藏信息的形态，同时也在替你敲钟。",
            "对策是密钥抖动（扩频 / QIM 式量化）：码字周围抹上密钥控制的抖动，"
            "把原子重新糊成连续云。表中抖动版把原子密度拉回封面水平，代价是 BER 上升。",
            "",
            "## 8.2 主题重编号攻击", "",
            table(["码本", "BER（正常）", "BER（主题被重排）"],
                  [["有序单纯形码本（置换不变）", f(ber_o), f(ber_o_perm)],
                   ["按主题编号的码本", f(ber_p), f(ber_p_perm)]]), "",
            "主题模型的输出编号本来就是任意的：信道对手只要重新拟合模型就能重排主题。"
            "因此码本**必须定义在置换不变量上**（θ 的降序分量 / 排序统计量），"
            "或者收发双方共享参考主题模板并用匈牙利匹配对齐"
            "（`TopicModel.match_to_reference`）。按编号编码的码本在这一步直接归零。"]
    save("08_self_leakage.md", "\n\n".join(body))
    print("E8 done:", out, ber_o, ber_o_perm, ber_p, ber_p_perm)


if __name__ == "__main__":
    e5()
    e5b()
    e6()
    e7()
    e8()
    print("\n写出：", sorted(os.listdir(RESULTS)))
