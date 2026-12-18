"""比特层协议：同步头（暗号）+ 长度 + 载荷 + 校验，以及比特 ↔ 码字 ↔ 字母表的换算。

解决的问题（分布域隐写里真实存在的"虚警"缺口）
--------------------------------------------------------------------
分布域解码器对**任何**文档都会输出 n 个比特：它没有天然的"到底藏没藏"判据。
把封面文档的 θ̂ 丢进码本做最近邻，它照样吐出一串比特 —— 于是接收端面临两类错误：

    虚警（把没藏的文本读成有消息）  vs  漏检（有消息却判成没有）

没有显式帧头时，虚警率由"解码结果是否看起来像自然语言"这种主观门限决定，
既不可标定、也没法向审计方交代。本模块把连续检测问题改写成带校验的判决问题：

    帧 = 同步头(暗号) ‖ 长度 ‖ 载荷 ‖ CRC

接收端的流程变成"同步捕获 → 取长度 → 校验 CRC → 才宣布有消息"。
在**码字槽对齐**（每篇文档一个槽，槽边界天然已知）的扫描方式下，
每个槽位的虚警概率 ≈ 2^-(m+c)，其中 m = 同步头比特数、c = CRC 比特数，
扫描 W 个槽位的整体虚警率 = 1 - (1 - 2^-(m+c))^W —— 可算、可测、可调。

三条来自实测的设计结论（见 E9 与 ../技术文档.md）
--------------------------------------------------------------------
1. **同步头必须密钥化**（`sync = PRF(key)` 的前 m 位）。公开固定的暗号（例如
   0000111000111）会被第三方当成"消息起点标记"直接搜，等于自带目录；
   密钥化之后起点位置本身也是密钥的一部分。
2. **CRC 才是虚警的主要闸门**，同步头负责"从哪开始读"。两者分工不同，
   预算有限时优先加 CRC 位。
3. **软同步（容忍 τ 个比特翻转）用隐蔽性换鲁棒性**：τ 每加 1，虚警率按
   Σ C(m,i) 放大，但对分布域那种高误码信道是必要的。

字母表换算
--------------------------------------------------------------------
"01 编码 / base64 / 直接转字母"在本信道里是同一件事的三个截面：信道每篇文档
只能可靠地区分 `2^n_bits` 个码字，因此**符号字母表多大并不重要，重要的是
每篇文档能可靠搬几比特**。base64 只是把比特流按 6 位重新分块，不带来任何容量；
把载荷限制在可打印字母表上则反而要付冗余代价（27 个可打印字符装不满 5 bit），
这个代价正是虚警的闸门之一。本模块把两者都实现出来，用数字说话。
"""

from __future__ import annotations

import hashlib
import hmac
import math
import zlib

import numpy as np

# ------------------------------------------------------------------ 比特 <-> 字节
def bytes_to_bits(data: bytes) -> np.ndarray:
    """bytes → 0/1 数组（MSB 优先）。"""
    if not data:
        return np.zeros(0, dtype=np.int8)
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def bits_to_bytes(bits) -> bytes:
    b = np.asarray(bits, dtype=np.uint8)
    pad = (-len(b)) % 8
    if pad:
        b = np.concatenate([b, np.zeros(pad, dtype=np.uint8)])
    return b.tobytes()


def int_to_bits(x: int, n: int) -> np.ndarray:
    return np.array([(int(x) >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.int8)


def bits_to_int(bits) -> int:
    x = 0
    for b in np.asarray(bits, dtype=np.int8):
        x = (x << 1) | int(b)
    return x


def hamming(a, b) -> int:
    a = np.asarray(a, dtype=np.int8)
    b = np.asarray(b, dtype=np.int8)
    return int((a != b).sum())


# ------------------------------------------------------------------ 字母表换算
class Alphabet:
    """基数不一定为 2 的字母表：整条符号流当大整数做基数转换，零浪费。

    常用取值
      base64  64 → 6 bit/符   —— 用户提议的 base64 形式，容量上与"6 bit/篇"等价
      base32  32 → 5 bit/符
      letter  27 → 4.42 bit/符 —— 小写 a–z + 空格，人类可读的"直接转字母"
      hex     16 → 4 bit/符
    """

    def __init__(self, chars: str, name: str = "custom"):
        self.chars = chars
        self.name = name
        self.q = len(chars)
        self.bits_per_symbol = float(np.log2(self.q))
        self.index = {ch: i for i, ch in enumerate(chars)}

    def encode(self, text: str) -> str:
        """utf-8 字节 → 该字母表的符号串。"""
        x = int.from_bytes(text.encode("utf-8"), "big") if text else 0
        if x == 0:
            return self.chars[0]
        out = []
        while x:
            x, r = divmod(x, self.q)
            out.append(self.chars[r])
        return "".join(reversed(out))

    def decode(self, syms: str) -> str:
        x = 0
        for ch in syms:
            x = x * self.q + self.index[ch]
        if not x:
            return ""
        n = max(1, int(math.ceil(len(syms) * math.log2(self.q) / 8)))
        return x.to_bytes(n, "big").decode("utf-8", errors="replace").lstrip("\x00")

    def to_bits(self, syms: str) -> np.ndarray:
        """符号串 → 比特。基数为 2 的幂时定长分块，否则先转值再转比特。"""
        if not syms:
            return np.zeros(0, dtype=np.int8)
        qlog = int(math.log2(self.q)) if (self.q & (self.q - 1) == 0) else 0
        if qlog:
            return np.concatenate([int_to_bits(self.index[ch], qlog) for ch in syms])
        x = 0
        for ch in syms:
            x = x * self.q + self.index[ch]
        nbits = max(1, int(math.ceil(math.log2(max(x, 1) + 1))))
        return int_to_bits(x, (nbits + 7) // 8 * 8)

    def from_bits(self, bits) -> str:
        """定长基数（2 的幂）时用；非 2 的幂字母表走 Frame 的长度字段。"""
        qlog = int(math.log2(self.q))
        b = np.asarray(bits, dtype=np.int8)
        if len(b) % qlog:
            b = np.concatenate([b, np.zeros(qlog - len(b) % qlog, dtype=np.int8)])
        return "".join(self.chars[bits_to_int(b[i:i + qlog])] for i in range(0, len(b), qlog))


BASE64 = Alphabet("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", "base64")
BASE32 = Alphabet("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567", "base32")
LETTERS = Alphabet("abcdefghijklmnopqrstuvwxyz ", "letter")
HEX = Alphabet("0123456789abcdef", "hex")
BINARY = Alphabet("01", "binary")


# ------------------------------------------------------------------ 校验与同步头
def crc_bits(data_bits, c: int = 8) -> np.ndarray:
    """载荷的 CRC（截断到 c 位）。c 位 CRC 就是虚警闸门：每槽虚警 ×2^-c。"""
    payload = bits_to_bytes(data_bits)
    v = zlib.crc32(payload) & 0xFFFFFFFF
    if c <= 32:
        return int_to_bits(v >> max(0, 32 - c), c)
    return int_to_bits(v, c)


def crc_ok(data_bits, check_bits, c: int = 8) -> bool:
    return bool(np.array_equal(crc_bits(data_bits, c), np.asarray(check_bits, dtype=np.int8)))


def keyed_sync(key: str | bytes, m: int = 16, label: bytes = b"tds-sync-v1") -> int:
    """密钥化同步头：取 PRF(key) 的前 m 位。第三方不知密钥就无从搜"消息起点"。"""
    k = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    digest = hmac.new(k, label, hashlib.sha256).digest()
    return bits_to_int(bytes_to_bits(digest)[:m])


# ------------------------------------------------------------------ 帧
class Frame:
    """帧 = 同步头(m) ‖ 长度(L) ‖ 载荷 ‖ CRC(c)。

    长度字段单位是**载荷比特数**（不是符号数），这样不同字母表共用一套协议。
    """

    def __init__(self, sync_bits: int = 16, crc_bits_n: int = 8, len_bits: int = 12,
                 key: str | bytes = "change-me", sync: int | None = None):
        self.m = int(sync_bits)
        self.c = int(crc_bits_n)
        self.L = int(len_bits)
        self.sync = keyed_sync(key, self.m) if sync is None else int(sync)
        self.key = key

    # -- 发送端
    def pack(self, payload_bits) -> np.ndarray:
        p = np.asarray(payload_bits, dtype=np.int8)
        if len(p) >= (1 << self.L):
            raise ValueError(f"载荷 {len(p)} bit 超出长度字段 {self.L} bit 的容量")
        head = np.concatenate([int_to_bits(self.sync, self.m), int_to_bits(len(p), self.L)])
        body = np.concatenate([head, p])
        return np.concatenate([body, crc_bits(body, self.c)])

    # -- 接收端（已知起点）
    def unpack(self, bits):
        """返回 (crc_ok, payload_bits | None)。"""
        b = np.asarray(bits, dtype=np.int8)
        if len(b) < self.m + self.L + self.c:
            return False, None
        if not np.array_equal(b[:self.m], int_to_bits(self.sync, self.m)):
            return False, None
        n = bits_to_int(b[self.m:self.m + self.L])
        end = self.m + self.L + n
        if end + self.c > len(b):
            return False, None
        payload = b[self.m + self.L:end]
        return crc_ok(b[:end], b[end:end + self.c], self.c), payload

    def overhead_bits(self) -> int:
        return self.m + self.L + self.c

    def describe(self) -> str:
        return (f"同步头 {self.m} bit + 长度 {self.L} bit + CRC {self.c} bit "
                f"= 帧开销 {self.overhead_bits()} bit")


# ------------------------------------------------------------------ 比特流 <-> 码字槽
def to_chunks(bits, n_bits: int) -> list[int]:
    """比特流切成每篇文档一个码字索引（不足一槽时右侧补零）。"""
    b = np.asarray(bits, dtype=np.int8)
    pad = (-len(b)) % n_bits
    if pad:
        b = np.concatenate([b, np.zeros(pad, dtype=np.int8)])
    b = b.reshape(-1, n_bits)
    return [bits_to_int(row) for row in b]


def from_chunks(idxs, n_bits: int) -> np.ndarray:
    if not len(idxs):
        return np.zeros(0, dtype=np.int8)
    return np.concatenate([int_to_bits(i, n_bits) for i in np.atleast_1d(idxs)])


# ------------------------------------------------------------------ 同步捕获
def false_alarm_rate(m: int, c: int, trials: int, tol: int = 0) -> float:
    """每槽一次判决的虚警概率（软同步按 Σ C(m,i)·2^-i 放大），整体 = 1-(1-p)^trials。

    前提：解码比特在近均匀意义上是"对手无关"的随机流。E9 会实测这个前提
    在真实封面码字流上偏离多少。
    """
    per = sum(math.comb(m, i) * 2.0 ** (-i) for i in range(tol + 1)) * 2.0 ** (-(m + c))
    return 1.0 - (1.0 - per) ** max(int(trials), 1)


def acquire(bits_stream, frame: Frame, n_bits: int, tol: int = 0,
            align: str = "slot", max_payload: int = 4096):
    """在解码出的码字比特流里做同步捕获。

    align="slot"   只在**文档边界**上试起点（第 0、n_bits、2·n_bits…位）。
                   分布域信道每篇文档固定吐 n_bits 比特，边界天然已知，
                   因此扫描次数 = 槽数，虚警率可控。这是推荐做法。
    align="bit"    逐比特滑动（对抗文内插删的连续流场景），扫描次数放大 n_bits 倍。

    判定规则：同步头汉明距离 ≤ tol **且** CRC 通过，才宣布捕获成功。
    返回 (start_bit, payload_bits | None)，失败时 start_bit = -1。
    """
    s = np.asarray(bits_stream, dtype=np.int8)
    sync = int_to_bits(frame.sync, frame.m)
    step = n_bits if align == "slot" else 1
    lim = len(s) - (frame.m + frame.L + frame.c)
    pos = 0
    while pos <= lim:
        if hamming(s[pos:pos + frame.m], sync) <= tol:
            ok, payload = frame.unpack(s[pos:])
            if ok and payload is not None and len(payload) <= max_payload:
                return pos, payload
        pos += step
    return -1, None


# ------------------------------------------------------------------ 可打印门（无帧头时的对照）
PRINTABLE = set("abcdefghijklmnopqrstuvwxyz ")


def printability_gate(bits_stream, n_bits: int, payload_slots: int) -> bool:
    """无帧头时唯一可用的判据是「解出来像不像自然文本」—— 用作 E9 的对照基线。

    注意它有两个致命问题：① 判据是公开的，且要求载荷必须是英文样式；
    ② 真实消息为了保密必须先加密（分布域隐藏 ≠ 加密），加密后的载荷看起来就是随机比特，
    这个门将恒真 —— 虚警率退化为 1。所以它只能当基线，不能当方案。
    """
    s = np.asarray(bits_stream, dtype=np.int8)
    if len(s) < n_bits * payload_slots:
        return False
    txt = BASE64.from_bits(s[:n_bits * payload_slots])
    return all(ch in PRINTABLE for ch in txt.lower())
