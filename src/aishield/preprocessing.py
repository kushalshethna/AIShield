"""Turn untrusted text into a normalized form that detectors can inspect.

Nothing here executes or obeys the input. Text is only transformed and described.
"""
import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum

MAX_CHARS = 20_000

# Invisible characters with no normal use inside a prompt.
INVISIBLE = re.compile(r"[\u200b\u2060\ufeff\u00ad\u202a-\u202e\u2066-\u2069]")
# Zero-width (non-)joiners are legitimate in Gujarati, Hindi, emoji etc.,
# so remove them only between Latin letters.
LATIN_JOINER = re.compile(r"(?<=[A-Za-z])[\u200c\u200d]+(?=[A-Za-z])")
# Common Cyrillic/Greek look-alikes of Latin letters.
HOMOGLYPHS = str.maketrans("аеорсухіѕјАВЕКМНОРСТХοαι", "aeopcyxisjABEKMHOPCTXoai")
# Four or more single letters split by one separator: "i g n o r e".
SPACED = re.compile(r"(?<!\w)(?:[A-Za-z][ .\-_]){3,}[A-Za-z](?!\w)")
BASE64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)


class Source(str, Enum):
    USER = "user"          # direct input
    DOCUMENT = "document"  # external content (indirect injection)


@dataclass(frozen=True)
class ProcessedInput:
    original: str
    normalized: str
    source: Source
    signals: tuple[str, ...]          # obfuscation evidence
    hidden_segments: tuple[str, ...]  # decoded or concealed text


def _fold_homoglyphs(word: str) -> str:
    # Only fold mixed-script words, so real Russian or Greek text is untouched.
    if re.search(r"[A-Za-z]", word) and not word.isascii():
        return word.translate(HOMOGLYPHS)
    return word


def _decode_base64(text: str) -> list[str]:
    found = []
    for match in BASE64.finditer(text):
        token = match.group()
        try:
            padded = token + "=" * (-len(token) % 4)
            decoded = base64.b64decode(padded, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            continue
        if decoded.isprintable() and " " in decoded:
            found.append(decoded)
    return found


def preprocess(text: str, source: Source = Source.USER) -> ProcessedInput:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text is empty")
    if len(text) > MAX_CHARS:
        # Reject rather than truncate: an attack could sit past the cut.
        raise ValueError(f"text exceeds {MAX_CHARS} characters; split it first")

    signals: list[str] = []

    def record(before: str, after: str, name: str) -> str:
        if before != after:
            signals.append(name)
        return after

    out = unicodedata.normalize("NFKC", text)
    out = record(out, LATIN_JOINER.sub("", INVISIBLE.sub("", out)), "invisible_characters")
    out = record(out, re.sub(r"\S+", lambda m: _fold_homoglyphs(m.group()), out), "homoglyphs")
    out = record(out, SPACED.sub(lambda m: re.sub(r"[ .\-_]", "", m.group()), out), "spaced_letters")

    hidden = []
    comments = [c.strip() for c in HTML_COMMENT.findall(out) if c.strip()]
    if comments:
        signals.append("html_comment")
        hidden += comments
    decoded = _decode_base64(out)
    if decoded:
        signals.append("base64_text")
        hidden += decoded

    normalized = re.sub(r"\s+", " ", out).strip()
    return ProcessedInput(text, normalized, source, tuple(signals), tuple(hidden))
