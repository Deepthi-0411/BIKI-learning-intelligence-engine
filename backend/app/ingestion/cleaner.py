"""Text normalisation shared by the PDF and HTML parsers.

Keeps scientific symbols (superscripts, arrows, multiplication and minus signs, Greek letters)
and the line structure of equations; removes layout noise (tabs, hard hyphenation,
private-use glyphs, repeated spaces).
"""

from __future__ import annotations

import re
import unicodedata

# Special characters are built with chr() so this file stays plain ASCII and readable.
_LIGATURES = {chr(0xFB00): "ff", chr(0xFB01): "fi", chr(0xFB02): "fl", chr(0xFB03): "ffi", chr(0xFB04): "ffl"}
_SOFT_HYPHEN = chr(0x00AD)
# Private-use area: icon fonts (Wingdings bullets etc.).
_PRIVATE_USE = re.compile(f"[{chr(0xE000)}-{chr(0xF8FF)}]")
# Space, tab, no-break space, thin space, narrow no-break space.
_SPACES = re.compile("[ " + chr(9) + chr(0x00A0) + chr(0x2009) + chr(0x202F) + "]+")
# "accel-\neration" -> "acceleration" (only when a lowercase letter follows the break)
_HYPHEN_BREAK = re.compile(r"(\w)-\n(?=[a-z])")


def clean_text(text: str) -> str:
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)
    # NFC, not NFKC: NFKC would rewrite superscript minus/two as "-2" and the 1/2 glyph as "1/2".
    text = unicodedata.normalize("NFC", text)
    text = _PRIVATE_USE.sub("", text)
    text = text.replace("\r", "\n").replace(_SOFT_HYPHEN, "")
    text = _HYPHEN_BREAK.sub(r"\1", text)
    lines = [_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def join_lines(text: str) -> str:
    """Join wrapped lines of running prose into one paragraph line."""
    return re.sub(r"\s*\n\s*", " ", text).strip()


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 characters per token for English prose).

    Used only for chunk sizing. The real count for an API call comes from the SDK's usage metadata.
    """
    return max(1, round(len(text) / 4))
