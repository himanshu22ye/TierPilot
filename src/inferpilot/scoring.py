import re
from fractions import Fraction

NUMBER = re.compile(
    r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:\s*/\s*\d+)?"
)
MARKER = re.compile(r"####|\b(?:final\s+)?answer(?:\s+is)?\s*:|\b(?:final\s+)?answer\s+is\b", re.I)
BOX = re.compile(r"\\boxed\s*\{([^{}]+)\}")
CONCLUSION = re.compile(r"^(?:therefore|thus|so|hence),\s+", re.I)


def numeric_value(value):
    value = value.strip().removeprefix("$").strip()
    if not NUMBER.fullmatch(value):
        return None
    numerator, _, denominator = value.replace(",", "").partition("/")
    try:
        return str(Fraction(numerator.strip()) / int(denominator or 1))
    except (ValueError, ZeroDivisionError):
        return None


def parse_answer(text, *, truncated=False):
    """Read an explicit final answer without searching earlier calculations."""
    text = text.replace("\u2212", "-").replace(r"\$", "$").replace("**", "").strip()
    text = re.sub(r"([+-])\s+(?=\d|\.\d)", r"\1", text)
    if not text:
        return None
    markers = list(MARKER.finditer(text))
    if any(re.search(r"\d", text[a.end():b.start()]) for a, b in zip(markers, markers[1:])):
        return None
    conclusion = text[markers[-1].end():] if markers else text.splitlines()[-1]
    if re.search(r"\d\s+(?:plus|minus|times|divided by|multiplied by|over|squared)\b", conclusion, re.I):
        return None
    if re.search(r"\b(?:minus|negative|plus)\s+\d", conclusion, re.I):
        return None
    if r"\boxed" in text:
        box = BOX.search(text)
        if not box or text.count(r"\boxed") != 1 or (markers and markers[-1].start() > box.start()):
            return None
        tail = text[box.end():].replace(r"\)", "").replace(r"\]", "").strip()
        if truncated and tail == "\\":
            tail = ""
        tail = tail.removeprefix("$")
        if re.search(r"\b(?:or|instead|incorrect|wrong)\b", tail, re.I):
            return None
        if not re.fullmatch(r"[a-zA-Z ]*(?:(?:of|to make) \d+ [a-zA-Z ]+)?[.!]?", tail):
            return None
        return numeric_value(box[1])

    # At the token limit, unclosed numbers may be prefixes or list indices.
    if truncated:
        return None
    last = text.splitlines()[-1].strip()
    if markers:
        last = text[markers[-1].end():].strip()
    last = last.removesuffix(".").strip()
    tagged = last.startswith("<number>")
    if tagged:
        last = last.removeprefix("<number>").strip().removeprefix("=").strip()
        last = last.removesuffix("</number>").removesuffix(".").strip()
        if re.fullmatch(r"<\d+>", last):
            last = last[1:-1]
    if not (markers or tagged or CONCLUSION.match(last)):
        return numeric_value(last)
    last = last.replace(r"\(", "").replace(r"\)", "")
    last = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", last)
    # A single quantity with a unit is acceptable. Reject equations and alternatives.
    match = re.fullmatch(r"[A-Za-z ,'’]*?(\$?" + NUMBER.pattern + r")(?:\s+[A-Za-z '’]+)?", last)
    if not match or re.search(r"\b(?:or|either|between|approximately|not)\b", last, re.I):
        return None
    return numeric_value(match[1])
