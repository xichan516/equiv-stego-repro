"""Minimal pure-Python ZIM reader used by the E23 corpus study.

Only the pieces needed by the experiments are implemented: directory entries,
cluster decompression (none/zlib/zstd), HTML blobs, plain-text extraction and
Project Gutenberg boilerplate removal.
"""

from __future__ import annotations

import html
import io
import re
import struct
from collections import defaultdict
from html.parser import HTMLParser

try:
    import zstandard
except ImportError:  # pragma: no cover
    zstandard = None


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        if tag in ("p", "br", "div", "h1", "h2", "h3", "li", "tr"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip:
            self.skip -= 1
        if tag in ("p", "div", "h1", "h2", "h3", "li", "tr"):
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def html_to_text(blob: bytes) -> str:
    parser = _TextExtractor()
    parser.feed(blob.decode("utf-8", "replace"))
    text = html.unescape("".join(parser.out))
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def strip_gutenberg(text: str) -> str:
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start != -1 and end != -1 and end > start:
        return text[start:end]
    return text


class ZimArchive:
    def __init__(self, path: str):
        self.path = path
        self.data = open(path, "rb").read()
        (self.magic, self.major, self.minor, self.uuid, self.article_count,
         self.cluster_count, self.url_ptr, self.title_ptr, self.cluster_ptr,
         self.mime_list, self.main_page, self.layout_page,
         self.checksum) = struct.unpack("<IHH16sIIQQQQIIQ", self.data[:80])
        self.mimes = self._read_mimes()
        self._urls = struct.unpack(
            "<%dQ" % self.article_count,
            self.data[self.url_ptr:self.url_ptr + 8 * self.article_count],
        )
        self._clusters = struct.unpack(
            "<%dQ" % self.cluster_count,
            self.data[self.cluster_ptr:self.cluster_ptr + 8 * self.cluster_count],
        )
        self.entries = [self._dirent(off) for off in self._urls]
        self._by_cluster = defaultdict(list)
        for entry in self.entries:
            if entry["mime"] < len(self.mimes) and self.mimes[entry["mime"]] == "text/html":
                self._by_cluster[entry["cluster"]].append(entry)

    def _cstr(self, pos: int) -> tuple[str, int]:
        end = self.data.index(b"\0", pos)
        return self.data[pos:end].decode("utf-8", "replace"), end + 1

    def _read_mimes(self) -> list[str]:
        pos = self.mime_list
        out = []
        while True:
            end = self.data.index(b"\0", pos)
            name = self.data[pos:end].decode("utf-8", "replace")
            pos = end + 1
            if not name:
                return out
            out.append(name)

    def _dirent(self, off: int) -> dict:
        pos = off
        mime, plen, ns, rev, cluster, blob = struct.unpack("<HBcIII", self.data[pos:pos + 16])
        pos += 16
        url, pos = self._cstr(pos)
        title, pos = self._cstr(pos)
        pos += plen
        return {
            "mime": mime, "ns": ns.decode("latin1"), "rev": rev,
            "cluster": cluster, "blob": blob, "url": url, "title": title,
        }

    def _cluster_bytes(self, index: int) -> bytes:
        start = self._clusters[index]
        end = self._clusters[index + 1] if index + 1 < self.cluster_count else self.checksum
        compression = self.data[start]
        payload = self.data[start + 1:end]
        if compression == 0:
            return payload
        if compression == 1:
            import zlib
            return zlib.decompress(payload)
        if compression == 5:
            if zstandard is None:
                raise RuntimeError("zstandard is required for this ZIM file")
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(payload)) as reader:
                return reader.read()
        raise ValueError("unsupported ZIM compression %d" % compression)

    @staticmethod
    def _blob(raw: bytes, first: int, offsets: tuple, index: int) -> bytes:
        start = first if index == 0 else offsets[index - 1]
        end = offsets[index]
        return raw[start:end]

    def _text_of_entry(self, raw: bytes, first: int, offsets: tuple, entry: dict) -> str:
        blob = self._blob(raw, first, offsets, entry["blob"])
        return strip_gutenberg(html_to_text(blob))

    def scan(self, verbose: bool = True) -> list[dict]:
        meta = []
        for ci in sorted(self._by_cluster):
            raw = self._cluster_bytes(ci)
            first = struct.unpack("<I", raw[:4])[0]
            count = (first - 4) // 4
            offsets = struct.unpack("<%dI" % count, raw[4:first])
            for entry in self._by_cluster[ci]:
                try:
                    text = self._text_of_entry(raw, first, offsets, entry)
                except Exception:
                    continue
                cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
                words = len(re.findall(r"[A-Za-z]+", text))
                lang = self._language(entry["title"], text, cjk, words)
                meta.append({
                    "title": entry["title"], "url": entry["url"], "lang": lang,
                    "chars": len(text), "words": words, "cjk": cjk,
                    "cluster": ci, "blob": entry["blob"],
                })
            if verbose:
                print("scanned cluster %d/%d" % (ci + 1, self.cluster_count), end="\r")
        if verbose:
            print("scanned %d HTML entries" % len(meta))
        return meta

    @staticmethod
    def _language(label: str, text: str, cjk: int, words: int) -> str:
        match = re.search(r"\(([a-z]{2})(?:_[a-z]{2})?\)\s*$", label, re.I)
        if match:
            return match.group(1).lower()
        if text and cjk / max(len(text), 1) > 0.25:
            return "zh"
        if text and words / max(len(text), 1) > 0.1:
            return "other"
        return "other"

    def read_texts(self, wanted: list[str], verbose: bool = True) -> dict[str, str]:
        wanted_set = set(wanted)
        by_cluster = defaultdict(list)
        for entry in self.entries:
            if entry["url"] in wanted_set and entry["mime"] < len(self.mimes):
                by_cluster[entry["cluster"]].append(entry)
        out = {}
        for ci in sorted(by_cluster):
            raw = self._cluster_bytes(ci)
            first = struct.unpack("<I", raw[:4])[0]
            count = (first - 4) // 4
            offsets = struct.unpack("<%dI" % count, raw[4:first])
            for entry in by_cluster[ci]:
                out[entry["url"]] = self._text_of_entry(raw, first, offsets, entry)
            if verbose:
                print("read cluster %d" % ci, end="\r")
        if verbose:
            print("read %d texts" % len(out))
        return out
