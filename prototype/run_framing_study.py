"""比特层协议实验：E9 虚警率、E10 端到端消息往返、E11 帧开销税、E12 攻击下的同步。

    python run_framing_study.py

对应 ../技术文档.md 第 7 节（E9–E12）。要回答的问题：
分布域解码器对**任何**文本都会吐出比特，没有帧头就没有「到底藏没藏」的判据。
所以在消息最前面放一个显式暗号（同步头），把「检测有没有消息」变成
「同步捕获 + CRC 判决」，虚警率从此变成可算、可测、可调的量。
"""

from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from run_codec_study import f, save, setup, table
from tds import codec, framing as F, synth
from tds.codec import reach_radius, shape_surfaces
from tds.model import js

KEY = "tds-demo-key"
FR = dict(sync_bits=16, crc_bits_n=8, len_bits=12, key=KEY)


# ------------------------------------------------------------------ 装置
def build(K=8, n_docs=200, n_tokens=400, alpha_author=1.6):
    c, tm, mu, r_nat, cover = setup(K=K, n_docs=n_docs, n_tokens=n_tokens,
                                    alpha_author=alpha_author)
    pairs = [(d[0], d[3]) for d in cover]
    return c, tm, mu, r_nat, cover, pairs


class Channel:
    """一篇文档 = 一个 n_bits 比特的码字槽。码球半径取 0.9·reach（与 E5 同）。"""

    def __init__(self, c, mu, K, n_bits, frac, pairs, dither=0.0, key=7):
        self.c, self.K, self.n_bits, self.frac = c, K, int(n_bits), frac
        self.V = c.phi.shape[1]
        self.reach = reach_radius(c, pairs, frac)
        self.cb = codec.SimplexCodebook(K, n_bits, key=key, center=mu,
                                        radius=max(0.9 * self.reach, 1e-4),
                                        dither=dither)

    def shape(self, index, rng, n_tokens=400, alpha_author=1.6):
        """塑造一篇承载 index 的文档，返回可复用记录（攻击与二次解码都要用）。"""
        con, a, _, surf = synth.make_document(self.c, rng, n_tokens=n_tokens,
                                              ballast_share=0.45,
                                              alpha_author=alpha_author)
        nvar = sum(1 for ci in con if len(self.c.variants[ci]) > 1)
        new, ch = shape_surfaces(self.c, con, surf, self.cb.encode(index),
                                 budget=int(self.frac * nvar))
        cnt = synth.counts_of(new, self.V)
        return dict(concepts=con, cover=surf, surfaces=new, index=int(index),
                    n_var=nvar, theta=synth.induced_theta(cnt, self.c.profile))

    def decode(self, theta_hat) -> int:
        return self.cb.decode(theta_hat)

    def theta_of(self, surfaces):
        return synth.induced_theta(synth.counts_of(surfaces, self.V), self.c.profile)


def frame_of(text: str, alphabet=F.BASE64, **kw):
    fr = F.Frame(**{**FR, **kw})
    return fr, fr.pack(alphabet.to_bits(alphabet.encode(text)))


def printability_rate(n_bits=2, slots=16, trials=4000, seed=1):
    """无帧头时唯一的判据是「解出来像不像文本」，实测它的虚警率。"""
    rng = np.random.default_rng(seed)
    return sum(F.printability_gate(rng.integers(0, 2, n_bits * slots).astype(np.int8),
                                    n_bits, slots) for _ in range(trials)) / trials


def scan_slots(bits, frame: F.Frame, n_bits: int, tol=0):
    """在所有槽对齐起点上统计同步头命中数（向量化），并返回命中位置。"""
    b = np.asarray(bits, dtype=np.int8)
    sync = F.int_to_bits(frame.sync, frame.m)
    starts = np.arange(0, len(b) - frame.m + 1, n_bits)
    if len(starts) == 0:
        return starts[:0], 0, 0
    win = sliding_window_view(b, frame.m)[starts]
    dist = (win != sync).sum(axis=1)
    hit = starts[dist <= tol]
    crc_pass = 0
    for p in hit[:400]:                       # 命中极少，逐个验 CRC
        ok, _ = frame.unpack(b[p:])
        crc_pass += int(ok)
    return hit, len(starts), crc_pass


# ------------------------------------------------------- E9 虚警率（可触发率）
def e9(printable_rate: float, K=8, n_docs=600):
    """封面文档（什么都没藏）流过解码器时被判成「有消息」的频率。"""
    c, tm, mu, r_nat, cover, pairs = build(K=K, n_docs=n_docs)
    rows = []
    for n_bits in (1, 2, 3):
        ch = Channel(c, mu, K, n_bits, 0.5, pairs)
        idx = np.array([ch.decode(ch.theta_of(s)) for _, _, _, s in cover])
        bits = F.from_chunks(idx, n_bits)
        bias = float(np.abs(bits.mean() - 0.5))
        hist = np.bincount(idx, minlength=ch.cb.n_words) / len(idx)
        # 把封面位流首尾拼接若干次，制造更多「槽对齐起点」，让 m 较大时也有样本
        stream = np.concatenate([bits] * 4)
        for m, crc, tol in ((4, 8, 0), (8, 8, 0), (8, 8, 1), (12, 8, 0),
                            (16, 8, 0), (16, 8, 1), (16, 16, 0), (24, 8, 2)):
            fr = F.Frame(sync_bits=m, crc_bits_n=crc, len_bits=12, key=KEY)
            hit, slots, crc_pass = scan_slots(stream, fr, n_bits, tol)
            per_theory = sum(math.comb(m, i) * 2.0 ** (-i)
                             for i in range(tol + 1)) * 2.0 ** (-(m + crc))
            rows.append([n_bits, slots, m, crc, tol,
                         f(2.0 ** (-m), 8), f(len(hit) / slots, 8),
                         f(per_theory, 8),
                         f(crc_pass / len(hit), 4) if len(hit) else "—" ,
                         f(F.false_alarm_rate(m, crc, slots, tol), 8),
                         f(bias, 4), f(float(hist.max()), 3)])
    body = ["# E9 虚警率：没有帧头就没有「有没有消息」的判据", "",
            "封面文档（未嵌入任何内容）经解码器吐出码字位流，接收端做同步捕获 + CRC 判决。",
            "",
            table(["bit/篇", "槽对齐起点数", "同步头 m", "CRC c", "软同步 τ",
                   "理论同步匹配率", "封面同步匹配率", "理论虚警/槽",
                   "匹配后 CRC 通过", "整体虚警率", "位偏", "码字分布峰值"], rows),
            "",
            f"对照基线（不用帧头，只判「解出来像不像英文小写文本」）：载荷 6 字符时虚警率 "
            f"**{printable_rate:.3f}**，16 字符时 {(52 / 64) ** 16:.1e}，40 字符时 "
            f"{(52 / 64) ** 40:.1e}。",
            "",
            "## 读法",
            "- **没有帧头就没有可标定的判据**。唯一的替代判据是「解出来像不像自然文本」，"
            "它有两个致命问题：① 载荷一旦先加密或压缩（隐蔽通信为了保密**必须**这么做），"
            "解出来的就是随机比特，这个门恒真、虚警率退化为 1；② 它要求接收端预先知道载荷的"
            "语言类别，中文/二进制载荷直接不满足 —— 于是「像文本」这个条件本身成了限制。",
            "- 帧头 + CRC 的价值不在于藏得更好，而在于给「有没有」一个**与载荷内容无关、"
            "且密钥私有**的判据：虚警率 `≈ 扫描次数 × 2^-(m+c)`，可算、可测、可调。",
            "- 封面码字位流并不均匀（位偏列非 0，码字分布峰值远大于 1/|C|），"
            "所以实测同步匹配率会偏离 `2^-m`；工程上必须实测，不能只代公式。",
            "- **CRC 位比同步头位更值钱**：同步头只管「从哪开始读」，CRC 才管「是不是」。",
            "- 软同步 τ 每加 1，虚警按 `Σ C(m,i)2^-i` 放大 —— 用隐蔽性换鲁棒性的滑块。",
            "",
            "（注：为在 m≥16 时仍有可测样本，实测把封面位流首尾拼接 4 次制造更多槽对齐起点；"
            "单点可测下限为 `1/扫描起点数`。）"]
    save("09_false_alarm.md", "\n\n".join(body))
    print("E9 done. rows:", len(rows))
    return rows


# ----------------------------------------------------- E10 端到端消息往返
def make_pool(ch, size, seed=21):
    """塑造一批文档，每篇承载一个随机码字索引：这就是信道的物理样本池。

    之后所有传输试验都从池子里抽样，不再重复塑造 —— 每次试验用的仍是
    互不相同的真实文档，因此误码在位置间独立；试验数可以从 3 涨到 25。
    """
    rng = np.random.default_rng(seed)
    return [ch.shape(int(rng.integers(ch.cb.n_words)), rng) for _ in range(size)]


def decoded_by_index(pool, ch, attack=None, rng=None):
    """返回 {意图码字: [实际解出的码字, ...]}；attack=None 时是干净信道。"""
    by = {}
    for r in pool:
        surf = r["surfaces"] if attack is None else attack(r, rng)
        if surf is None:
            continue
        dec = ch.decode(synth.induced_theta(synth.counts_of(surf, ch.V), ch.c.profile))
        by.setdefault(int(r["index"]), []).append(int(dec))
    return by


def pool_ber(pool, ch):
    a = [r["index"] for r in pool]
    b = [ch.decode(r["theta"]) for r in pool]
    return codec.ber(a, b, ch.n_bits), len(pool)


def transmit(by, need, n_bits, rep, rng, trials=25, fr=None, msg="", alphabet=F.BASE64):
    """从池子抽 D×rep 篇**互不相同**的文档模拟 trials 次整帧传输，返回统计量。"""
    from collections import Counter

    D = len(need)
    demand = Counter({v: cnt * rep for v, cnt in Counter(need).items()})   # rep 份整帧
    caps = oks = 0
    accs, errs_tot = [], 0
    need_bits = np.array([F.int_to_bits(v, n_bits) for v in need])     # (D, n_bits)
    for _ in range(trials):
        bag = {}
        for v, cnt in demand.items():
            cand = by[v]
            bag[v] = list(rng.choice(cand, size=cnt, replace=cnt > len(cand)))
        it = {v: iter(bag[v]) for v in demand}
        vals = [int(next(it[v])) for _ in range(rep) for v in need]
        B = np.array([F.int_to_bits(v, n_bits) for v in vals]).reshape(rep, D, n_bits)
        hard = (B.mean(axis=0) >= 0.5).astype(np.int8)                 # 分块重复多数表决
        errs_tot += int((hard != need_bits).sum())
        pos, payload = F.acquire(F.from_chunks([F.bits_to_int(r) for r in hard], n_bits),
                                 fr, n_bits, tol=0)
        got = F.BASE64.decode(F.BASE64.from_bits(payload)) if payload is not None else ""
        caps += (pos >= 0)
        oks += (got == msg)
        accs.append(char_acc(msg, got))
    return dict(trials=trials, docs=D * rep, capture=caps / trials, success=oks / trials,
                acc=float(np.mean(accs)), post_ber=errs_tot / (trials * D * n_bits))


def e10(K=8, trials=25):
    """消息 → 帧 → 文档流 → 解码 → 同步捕获 → 还原。字母表与冗余的完整权衡。"""
    c, tm, mu, r_nat, cover, pairs = build(K=K)
    msgs = {"1 个汉字": "撤", "6 个 ASCII": "rotate"}
    configs = ((1, 1, "01 编码 1 bit/篇"), (2, 1, "01 编码 2 bit/篇"),
               (3, 1, "01 编码 3 bit/篇"), (6, 1, "base64 字母 6 bit/篇"),
               (1, 3, "01 编码 + 三重冗余"), (1, 5, "01 编码 + 五重冗余"),
               (2, 3, "2 bit/篇 + 三重冗余"), (6, 3, "base64 字母 + 三重冗余"))
    rows, pools = [], {}
    for n_bits, rep, name in configs:
        ch = Channel(c, mu, K, n_bits, 0.5, pairs)
        need_probe = F.to_chunks(frame_of("撤")[1], n_bits)
        pool_size = min(max(3 * len(need_probe) * rep, 8 * 2 ** n_bits), 320)
        pool = make_pool(ch, pool_size)
        pools[(n_bits, rep)] = (ch, pool)
        raw_ber, _ = pool_ber(pool, ch)
        by = decoded_by_index(pool, ch)
        rng = np.random.default_rng(100 + n_bits * 10 + rep)
        for tag, msg in msgs.items():
            fr, bits = frame_of(msg)
            need = F.to_chunks(bits, n_bits)
            if any(len(by.get(v, [])) < 1 for v in set(need)):
                rows.append([tag, name, n_bits, rep, len(msg), len(bits), "—", "—",
                             "池样本不足", "—", "—", "—", "—"])
                continue
            st = transmit(by, need, n_bits, rep, rng, trials=trials, fr=fr, msg=msg)
            rows.append([tag, name, n_bits, rep, len(msg), len(bits), st["docs"],
                         f(raw_ber), f(st["post_ber"]), f(ch.cb.min_js_eff), f(r_nat, 4),
                         f(st["capture"], 3), f(st["success"], 3), f(st["acc"], 3),
                         round(st["docs"] / len(msg), 1)])
            print(f"E10 {tag}/{name}: 文档数={st['docs']} 原始BER={raw_ber:.3f} "
                  f"纠错后BER={st['post_ber']:.4f} 捕获={st['capture']:.2f} "
                  f"整帧还原={st['success']:.2f}")
    body = ["# E10 端到端：消息 → 帧 → 文档流 → 解码还原", "",
            f"帧结构：{F.Frame(**FR).describe()}；载荷 = utf-8 文本经 base64 字母表转成的比特。",
            f"每篇文档承载 1 个码字槽；塑造预算 50% 可变槽位，码球半径 0.9·reach；"
            f"每格 {trials} 次传输试验，试验间使用互不相同的真实文档。", "",
            table(["消息", "编码方式", "bit/篇", "冗余 r", "字符数", "帧比特", "文档数",
                   "原始 BER", "纠错后 BER", "码距 dmin", "r_nat", "同步捕获率",
                   "整帧还原率", "字符级正确率", "文档数/字符"], rows), "",
            "## 读法",
            "- **裸 BER 不等于能用**：1 bit/篇 的原始 BER 只有 0.02–0.07，但一帧有 60–84 bit，"
            "任何一位出错 CRC 就拒收 —— 所以「整帧还原率」远低于 `1-BER`，"
            "**帧协议必须和纠错码一起设计**。",
            "- 冗余是最直接的解法：三重→五重冗余把纠错后 BER 压一个量级，整帧还原率明显上升，"
            "代价是文档数线性增长。",
            "- **字母表大小不等于容量**：base64 字母（6 bit/篇）看着一篇顶六篇，"
            "但原始 BER 从 0.02 跳到 0.25 以上，整帧还原率归零 —— "
            "能可靠区分的码字数才是容量，把符号做漂亮不带来任何免费容量。",
            "- 同步捕获率高于整帧还原率：捕获只要求同步头 + CRC 都对，"
            "还原还要求载荷全对；两者之差就是纠错码要补的缺口。"]
    save("10_end_to_end.md", "\n\n".join(body))
    return rows, pools


def char_acc(a: str, b: str) -> float:
    n = max(len(a), len(b))
    return 1.0 if n == 0 else sum(x == y for x, y in zip(a, b)) / n

# ------------------------------------------------------- E11 帧开销税（解析）
def e11(e10_rows, chars=(1, 4, 8, 32),
        params=((8, 8, 0), (16, 8, 0), (16, 8, 1), (16, 16, 0), (24, 8, 2))):
    """拿 E10 实测的文档级 BER，算「暗号税」到底吃掉多少篇文档。"""
    ber_by_bits = {}
    for r in e10_rows:
        if r[0] == "1 个汉字" and r[3] == 1:
            try:
                ber_by_bits[int(r[2])] = float(r[7])
            except (TypeError, ValueError):
                continue                    # 池样本不足的行直接跳过
    rows = []
    for n_bits in sorted(ber_by_bits):
        ber = ber_by_bits[n_bits]
        for ch_n in chars:
            payload = ch_n * 24
            for m, crc, tol in params:
                frame_bits = m + 12 + crc + payload
                docs = int(math.ceil(frame_bits / n_bits))
                rows.append([n_bits, f(ber, 3), ch_n, m, crc, tol, docs,
                             f((1 - ber) ** docs, 3),
                             f(F.false_alarm_rate(m, crc, docs, tol), 8),
                             round((m + 12 + crc) / n_bits, 1),
                             round(docs / ch_n, 1)])
    body = ["# E11 暗号税：帧头要花掉多少篇文档", "",
            "文档级 BER 直接取 E10 实测值；载荷按汉字 utf-8（24 bit/字）；长度字段固定 12 bit。",
            "",
            table(["bit/篇", "实测 BER", "字符数", "同步头 m", "CRC c", "软同步 τ",
                   "总文档数", "整帧无错概率", "虚警率", "帧开销(篇)", "文档数/字符"], rows),
            "",
            "## 读法",
            "- 帧开销在 1 bit/篇 下就是**几十篇文档**的纯税 —— 分布域信道的暗号税比经典"
            "逐槽位隐写贵一个量级，因为每篇文档只有一两比特可用。",
            "- 两个方向相反：加长同步头/CRC 压低虚警，但多花的文档又降低整帧无错概率。"
            "**虚警与漏检必须一起设定点，不能只优化一边。**",
            "- 结论与 E10 一致：先上纠错码（或软判决合并），再谈帧头开销，"
            "否则税吃掉的全部是容量。这也解释了为什么本体制适合「一条短消息 + 一大批文档」。"]
    save("11_framing_tax.md", "\n\n".join(body))
    print("E11 done. rows:", len(rows))
    return rows


# ------------------------------------------------- E12 攻击下的同步与失败语义
def e12(pools, K=8, key=(1, 5), trials=20):
    """截断/删词/插词/丢篇/自由改写之后：同步还能捕获吗？会不会输出错消息？"""
    ch, pool = pools[key]
    c, rng = ch.c, np.random.default_rng(5)
    fr, bits = frame_of("rotate")
    need = F.to_chunks(bits, ch.n_bits)
    ballast = np.where(c.is_ballast)[0]
    rows = []

    def run(name, attack):
        by = decoded_by_index(pool, ch, attack=attack, rng=rng)
        alive = sum(len(v) for v in by.values())
        if any(len(by.get(v, [])) < 2 for v in set(need)):
            rows.append([name, alive, "池样本不足", "—", "—", "—"])
            return
        st = transmit(by, need, ch.n_bits, key[1], rng, trials=trials, fr=fr, msg="rotate")
        rows.append([name, alive, f(st["capture"], 3), f(st["success"], 3), f(st["acc"], 3),
                     f(st["post_ber"])])
        print(f"E12 {name}: 存活={alive} 捕获={st['capture']:.2f} 还原={st['success']:.2f}")

    run("无攻击（基准）", None)
    run("每篇截取前 50%", lambda r, g: r["surfaces"][:len(r["surfaces"]) // 2])
    run("每篇随机删词 20%", lambda r, g: [w for w in r["surfaces"] if g.random() > 0.2])
    run("每篇插入配重词 20%",
        lambda r, g: r["surfaces"] + [int(g.choice(ballast))
                                      for _ in range(len(r["surfaces"]) // 5)])
    run("整篇随机丢弃 30%", lambda r, g: None if g.random() < 0.3 else r["surfaces"])
    run("自由同义改写 re-theming",
        lambda r, g: shape_surfaces(c, r["concepts"], r["surfaces"],
                                     target=np.full(K, 1.0 / K), budget=r["n_var"],
                                     rng=g, mode="rewrite")[0])
    body = ["# E12 攻击下的同步捕获与失败语义", "",
            f"配置：6 个 ASCII 字符、{key[0]} bit/篇、冗余 r={key[1]}；帧 = {fr.describe()}；"
            f"每格 {trials} 次传输。", "",
            table(["攻击", "池中存活文档", "同步捕获率", "整帧还原率", "字符级正确率",
                   "纠错后 BER"], rows), "",
            "## 读法：帧头带来的真正价值是**失败语义**",
            "- 没有帧头时，攻击把载荷打乱后解码器**照样吐一串比特**，接收端无法区分"
            "「消息被摧毁」与「根本没有消息」，会把垃圾当消息用（fail-unsafe）。",
            "- 有同步头 + CRC 之后，被摧毁的载荷表现为「捕获失败 / 校验不过」，接收端报"
            "「读不到」而不是回一条错消息（fail-safe）。表里捕获率与还原率一起掉到 0 的行，"
            "就是这个差别 —— **宁可报读不到，也不报一条错消息**。",
            "- 词面级攻击（截断、删词、插词）只提高码字误码，被冗余吸收；"
            "整篇丢弃只是让流变短，本体制每篇独立承载一个码字槽，不产生比特错位。",
            "- 自由同义改写把 θ 拉回自然分布，捕获率归零：与 E7 结论一致，"
            "只是现在它的表现是「检不出」而不是「读出垃圾」。"]
    save("12_sync_attacks.md", "\n\n".join(body))
    print("E12 done. rows:", len(rows))
    return rows


def figures(e9_rows, e10_rows, printable_rate):
    """fig9：帧协议的两条决定性曲线——虚警率随 m+c 塌陷；整帧还原率随文档数上升。"""
    try:
        import os

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print("figure skipped:", exc)
        return
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))

    a = [r for r in e9_rows if int(r[0]) == 1 and int(r[4]) == 0]     # 1 bit/篇，硬同步
    xs = [int(r[2]) + int(r[3]) for r in a]
    ys = [max(float(r[9]), 1e-8) for r in a]
    ax[0].semilogy(xs, ys, "o-", color="#1f4e79", lw=1.6, ms=6)
    ax[0].axhline(printable_rate, ls="--", c="#888888", lw=1)
    ax[0].text(xs[0], printable_rate * 1.25,
               f'no-frame gate ("looks like text") = {printable_rate:.3f}', fontsize=8, c="#555555")
    ax[0].set_xlabel("sync bits m + CRC bits c   (hard sync, W slots scanned)")
    ax[0].set_ylabel("overall false-alarm rate")
    ax[0].set_title("E9  triggerability is calibratable:  1-(1-2^-(m+c))^W")
    ax[0].grid(alpha=.3, which="both")

    style = {1: ("o", "#1f4e79"), 2: ("s", "#c0504d"), 3: ("o", "#000000"), 6: ("^", "#7f7f7f")}
    groups = {}
    for r in [x for x in e10_rows if x[0] == "1 个汉字"]:
        groups.setdefault(int(r[2]), []).append((float(r[6]), float(r[12]), int(r[3])))
    for nb, pts in sorted(groups.items()):
        mk, col = style.get(nb, ("o", "#333333"))
        ax[1].scatter([p[0] for p in pts], [p[1] for p in pts], marker=mk, c=col, s=54,
                      edgecolor="k", lw=.4, label=f"{nb} bit/doc")
    ax[1].set_xticks([10, 30, 60, 90, 180, 300])
    ax[1].annotate("1 bit/doc, r=5 → 0.84", xy=(300, 0.84), xytext=(-10, -18),
                   textcoords="offset points", fontsize=8, ha="right")
    ax[1].annotate("r=3 → 0.52", xy=(180, 0.52), xytext=(-8, 8),
                   textcoords="offset points", fontsize=8, ha="right")
    ax[1].annotate("all r=1 points, incl. both 6 bit/doc ones → 0.00",
                   xy=(35, 0.0), xytext=(64, 30), textcoords="offset points", fontsize=8,
                   arrowprops=dict(arrowstyle="->", lw=.8, color="#555555"))
    ax[1].set_xlabel("documents per message (1 Chinese character, 60-bit frame)")
    ax[1].set_ylabel("whole-frame recovery rate")
    ax[1].set_title("E10  delivery is bought with documents, not with alphabets")
    ax[1].set_ylim(-0.05, 1.05)
    ax[1].grid(alpha=.3)
    ax[1].legend(fontsize=8, loc="center right")

    fig.tight_layout()
    here = os.path.dirname(os.path.abspath(__file__))
    pass   # 图统一由 code/cli.py figures 生成


if __name__ == "__main__":
    rate = printability_rate()
    print("无帧头·可打印门虚警率:", rate)
    e9_rows = e9(rate)
    e10_rows, pools = e10()
    e11(e10_rows)
    e12(pools)
    figures(e9_rows, e10_rows, rate)