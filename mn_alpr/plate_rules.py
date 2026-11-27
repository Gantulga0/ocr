"""Syntactic rules for Mongolian plates (validation, constrained decoding, voting, scoring).

Formats handled
  * standard series : 4 digits + 3 letters          1234 УБА   (first two letters = region code)
  * diplomatic (ДК) : 4 digits + the 2 letters ДК   1234 ДК    (red plate, only two letters)
A letter group that starts with ДК is therefore complete after two letters; any other
letter group needs exactly three letters.
"""
import re
from .charset import LETTERS, LATIN2CYR

DIPLOMATIC = "ДК"
PLATE_RE = re.compile(r"^(\d{4})(%s|(?!%s)[%s]{3})$" % (DIPLOMATIC, DIPLOMATIC, LETTERS))
LETTERS_RE = re.compile(r"^(%s|(?!%s)[%s]{3})$" % (DIPLOMATIC, DIPLOMATIC, LETTERS))
DIGITS_RE = re.compile(r"^\d{4}$")

# Region codes (Wikipedia: Vehicle registration plates of Mongolia; MongoliaFocus)
REGION_CODES = {
    "АР": "Архангай", "БН": "Баянхонгор", "БР": "Багануур (УБ)", "БӨ": "Баян-Өлгий",
    "БУ": "Булган", "ГА": "Говь-Алтай", "ГС": "Говьсүмбэр", "ДА": "Дархан-Уул",
    "ДГ": "Дорноговь", "ДО": "Дорнод", "ДУ": "Дундговь", "ОР": "Орхон",
    "ХЭ": "Хэнтий", "ХО": "Ховд", "ХӨ": "Хөвсгөл", "НА": "Налайх (УБ)",
    "ӨМ": "Өмнөговь", "ӨВ": "Өвөрхангай", "СЭ": "Сэлэнгэ", "СҮ": "Сүхбаатар",
    "СБ": "Сүхбаатар хот", "ТӨ": "Төв", "УБ": "Улаанбаатар", "УН": "Улаанбаатар",
    "УА": "Улаанбаатар", "УЕ": "Улаанбаатар", "УК": "Улаанбаатар", "УВ": "Увс",
    "ЗА": "Завхан",
    # special series
    "ДК": "Дипломат", "ЦА": "Цэрэг", "ХЦ": "Хилийн цэрэг",
}
SERIAL_LETTERS = "АБВГДЕЗИКЛМНОӨПРСТУҮХЦЧЭЯ"  # letters observed on plates (3rd position)


def normalize(text: str) -> str:
    """Upper-case, map look-alike Latin letters to Cyrillic, strip separators."""
    t = text.upper().translate(LATIN2CYR)
    return re.sub(r"[^0-9%s]" % LETTERS, "", t)


def is_valid(text: str) -> bool:
    return PLATE_RE.match(normalize(text)) is not None


def is_diplomatic(text: str) -> bool:
    m = PLATE_RE.match(normalize(text))
    return bool(m) and m.group(2) == DIPLOMATIC


def region_of(text: str):
    m = PLATE_RE.match(normalize(text))
    return REGION_CODES.get(m.group(2)[:2]) if m else None


def plausibility(text: str) -> float:
    """0..1 prior used during multi-frame voting."""
    m = PLATE_RE.match(normalize(text))
    if not m:
        return 0.0
    letters = m.group(2)
    if letters == DIPLOMATIC:
        return 1.0
    s = 0.6
    if letters[:2] in REGION_CODES:
        s += 0.3
    if letters[2] in SERIAL_LETTERS:
        s += 0.1
    return s


def pretty(text: str) -> str:
    t = normalize(text)
    m = PLATE_RE.match(t)
    return f"{m.group(1)} {m.group(2)}" if m else t


# ---------------------------------------------------------------- grammar automaton
# Used by the constrained CTC decoder. A "kind" is the type of text line:
#   full    -> whole single-line plate (digits + letters)
#   digits  -> top row of a two-line plate
#   letters -> bottom row of a two-line plate
def allowed_next(prefix: str, kind: str):
    """Which symbol classes may follow `prefix`: 'digit', 'letter' or None (must stop)."""
    if kind == "digits":
        return "digit" if len(prefix) < 4 else None
    if kind == "full":
        if len(prefix) < 4:
            return "digit"
        rest = prefix[4:]
    else:  # letters
        rest = prefix
    if len(rest) < 2:
        return "letter"
    if len(rest) == 2:
        return None if rest == DIPLOMATIC else "letter"
    return None


def is_complete(prefix: str, kind: str) -> bool:
    if kind == "digits":
        return DIGITS_RE.match(prefix) is not None
    if kind == "letters":
        return LETTERS_RE.match(prefix) is not None
    return PLATE_RE.match(prefix) is not None
