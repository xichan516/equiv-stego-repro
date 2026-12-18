"""tds —— 主题分布隐写（Topic-Distribution Steganography）原型库。

模块：
    model    主题模型封装（φ/π/θ、词主题画像、规范置换序、模板配对）
    metrics  词级分散度/杠杆、文本信息质量、语料形态诊断
    synth    合成语料（概念层/表层二重结构）与真实语料加载
    codec    单纯形码本、编解码、载体塑造
"""

from . import codec, independent, metrics, model, synth, zim  # noqa: F401

__all__ = ["codec", "independent", "metrics", "model", "synth", "zim"]
__version__ = "0.1.0"
