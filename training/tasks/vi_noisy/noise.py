"""Vietnamese spelling noise: unaccented, partly accented and teencode copies of a text."""

from __future__ import annotations

import random
import re
from pathlib import Path

from .text import nfc, strip_all, strip_tones

# Common chat abbreviations, standard form -> variants, most common first (teen weights a
# variant by 1 / its rank). Deliberately short: extend it with --lexicon from a real corpus.
BUILTIN_LEXICON: dict[str, list[str]] = {
    "không": ["ko", "k", "hk", "hông", "khum", "kh"],
    "được": ["dc", "đc", "đk", "dk"],
    "biết": ["bít", "bik", "bit"],
    "vậy": ["v", "z", "zậy", "dzậy"],
    "rồi": ["r", "rùi", "ròi"],
    "với": ["vs", "zới"],
    "gì": ["j", "gi"],
    "bạn": ["bn", "b"],
    "mình": ["mk", "mik", "mh"],
    "anh": ["a"],
    "em": ["e"],
    "chị": ["c"],
    "tôi": ["t", "tui"],
    "người": ["ng"],
    "nhưng": ["nhg"],
    "trước": ["trc"],
    "cũng": ["cg"],
    "chưa": ["chx"],
    "bây giờ": ["bh", "bjo", "bi h"],
    "yêu": ["iu"],
    "thích": ["thik", "thix"],
    "quá": ["wá", "qá", "qa"],
    "nhiều": ["nhìu", "nhiu"],
    "hôm nay": ["hnay", "hum nay", "hn"],
    "hôm qua": ["hqua", "hum qua"],
    "ngày mai": ["mai", "ngày mai"],
    "tin nhắn": ["tn", "ib"],
    "nhắn tin": ["ib", "nt"],
    "số điện thoại": ["sđt", "sdt"],
    "điện thoại": ["đt", "dt"],
    "tài khoản": ["tk"],
    "mật khẩu": ["mk", "pass"],
    "giúp": ["júp", "giup"],
    "làm ơn": ["lm ơn", "lmơn"],
    "làm": ["lm"],
    "khách hàng": ["kh", "KH"],
    "thanh toán": ["tt", "ttoan"],
    "chuyển khoản": ["ck"],
    "hoá đơn": ["hđ", "hd"],
    "dịch vụ": ["dv"],
    "đơn hàng": ["đh", "dh", "đơn"],
    "sản phẩm": ["sp"],
    "nhé": ["nha", "nhe", "nk"],
    "ạ": ["a", "ak", "ah"],
    "thì": ["thi", "thì"],
    "là": ["lè", "la"],
    "đi": ["đii", "di"],
    "ơi": ["ơiii", "oi"],
    "trả lời": ["tl", "rep"],
    "bao giờ": ["bh", "bgio"],
    "bao nhiêu": ["bn", "bnhiu"],
    "tiền": ["xiền", "tiền"],
    "luôn": ["lun"],
    "muốn": ["mún", "muon"],
    "hủy": ["huỷ", "hủy"],
}

# Old/new tone placement in open syllables ("hoá"/"hóa", "thuý"/"thúy"). Lexicon keys are
# expanded to both spellings so either one in the data matches.
_TONE_SWAP = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
_TONE_SWAP.update({v: k for k, v in list(_TONE_SWAP.items())})
_TONE_SWAP_RE = re.compile("(%s)(?!\\w)" % "|".join(map(re.escape, _TONE_SWAP)))

_WORD_RE = re.compile(r"\w+|\W+")
_ALPHA_RE = re.compile(r"^[^\W\d_]+$")


def match_case(src: str, out: str) -> str:
    if src[:1].isupper() and out[:1].islower():
        return out[:1].upper() + out[1:]
    return out


def load_lexicon(paths: list[Path], fmt: str, builtin: bool) -> dict[str, list[str]]:
    lex: dict[str, list[str]] = {}

    def add(std: str, variants: list[str]):
        std = nfc(std.strip().lower())
        vs = [nfc(v.strip()) for v in variants if v.strip()]
        if not std or not vs:
            return
        for key in {std, _TONE_SWAP_RE.sub(lambda m: _TONE_SWAP[m.group(1)], std)}:
            cur = lex.setdefault(key, [])
            cur.extend(v for v in vs if v not in cur and v.lower() != key)

    if builtin:
        for std, vs in BUILTIN_LEXICON.items():
            add(std, vs)
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                line = line.split("#", 1)[0].rstrip("\r\n")
                if not line.strip():
                    continue
                cols = line.split("\t")
                if len(cols) != 2:
                    raise SystemExit(f"{path}:{n}: expected two tab-separated columns")
                if fmt == "standard-noisy":
                    add(cols[0], cols[1].split("|"))
                else:
                    add(cols[1], [cols[0]])
    return {k: v for k, v in lex.items() if v}


class Noiser:
    def __init__(self, lexicon: dict[str, list[str]], rng: random.Random, args):
        self.lex = lexicon
        self.rng = rng
        self.a = args
        keys = sorted(lexicon, key=len, reverse=True)
        self.lex_re = (
            re.compile(r"(?<!\w)(%s)(?!\w)" % "|".join(map(re.escape, keys)), re.IGNORECASE)
            if keys else None
        )

    def strip(self, s: str) -> str:
        return strip_all(s)

    def partial(self, s: str) -> str:
        rng = self.rng
        for _ in range(5):
            out = []
            for tok in _WORD_RE.findall(s):
                if tok[0].isalnum() or tok[0] == "_":
                    r = rng.random()
                    if r < self.a.partial_keep:
                        pass
                    elif r < self.a.partial_keep + (1 - self.a.partial_keep) / 2:
                        tok = strip_tones(tok)
                    else:
                        tok = strip_all(tok)
                out.append(tok)
            res = "".join(out)
            if res != s:
                return res
        return res

    def spell(self, w: str) -> str:
        """Teencode spelling rules on one alphabetic word."""
        rng, low = self.rng, w.lower()
        if low.startswith("ph") and rng.random() < 0.7:
            w = match_case(w, "f" + w[2:])
        elif low.startswith("qu") and rng.random() < 0.7:
            w = match_case(w, "w" + w[2:])
        elif low.startswith("gi") and len(w) > 2 and rng.random() < 0.6:
            w = match_case(w, "j" + w[2:])
        low = w.lower()
        if low.endswith("ch") and len(w) > 2 and rng.random() < 0.6:
            w = w[:-2] + "k"
        elif low.endswith("c") and len(w) > 1 and rng.random() < 0.4:
            w = w[:-1] + "k"
        return w

    def teen(self, s: str) -> str:
        rng, a = self.rng, self.a
        pieces, pos = [], 0
        matches = list(self.lex_re.finditer(s)) if self.lex_re else []
        for m in matches + [None]:
            end = m.start() if m else len(s)
            for tok in _WORD_RE.findall(s[pos:end]):
                if _ALPHA_RE.match(tok) and rng.random() < a.rule_rate:
                    tok = self.spell(tok)
                pieces.append(tok)
            if m is None:
                break
            src = m.group(0)
            if rng.random() < a.teen_rate:
                options = self.lex[nfc(src.lower())]
                # lexicon lists are most common first: weight by 1 / rank
                pick = rng.choices(options, weights=[1 / (i + 1) for i in range(len(options))])[0]
                pieces.append(match_case(src, pick))
            else:
                pieces.append(src)
            pos = m.end()
        out = "".join(pieces)

        r = rng.random()
        if r < a.teen_strip:
            out = strip_all(out)
        elif r < a.teen_strip + (1 - a.teen_strip) / 2:
            out = self.partial(out)
        if rng.random() < a.teen_lower:
            out = out.lower()
        if rng.random() < a.teen_stretch:
            words = [m for m in re.finditer(r"\w+", out) if m.group(0)[-1].lower() in "aeiouy"]
            if words:
                m = rng.choice(words)
                out = out[: m.end()] + m.group(0)[-1] * rng.randint(1, 3) + out[m.end():]
        return out

    def apply(self, name: str, s: str) -> str:
        return getattr(self, name)(s)
