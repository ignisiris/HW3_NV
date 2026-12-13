import re
import unicodedata
from calendar import month_name
from decimal import Decimal
from functools import cache
from string import ascii_lowercase

import cmudict
import inflect
from speechbrain.utils.text_to_sequence import expand_abbreviations

_numbers = inflect.engine()
_punctuation = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "—": ", ",
        "–": " - ",
        "…": "...",
        "‑": "-",
    }
)
_alphabet = (
    "ay bee see dee ee eff gee aitch eye jay kay ell em en oh pee cue "
    "ar ess tee you vee double-you ex why zee"
)
_letter_names = dict(zip(ascii_lowercase, _alphabet.split(), strict=True))
_month = r"January|February|March|April|May|June|July|August|September|October|November|December"
_pronunciations = cache(cmudict.dict)


def _is_acronym(letters):
    dictionary = _pronunciations()
    pronunciations = dictionary.get(letters)
    if not pronunciations:
        return False

    # NASA читаем как слово, а FBI по буквам. В словаре есть оба варианта.
    spelling = [
        phone.rstrip("012")
        for letter in letters
        for phone in (["EY"] if letter == "a" else dictionary[letter][0])
    ]
    for phones in pronunciations:
        if [phone.rstrip("012") for phone in phones] == spelling:
            return False
    return True


def _abbreviation(match):
    token = match.group()
    letters = token.replace(".", "").lower()
    if "." not in token and _is_acronym(letters):
        return token
    spoken = " ".join(_letter_names[letter] for letter in letters)
    # Последняя точка в U.S. может заодно заканчивать предложение.
    if token.endswith(".") and re.match(
        r'\s*(?:$|["\')]|(?:He|She|It|They|We|I|Then|The|This|That)\b)',
        match.string[match.end() :],
    ):
        spoken += "."
    return spoken


_amount = r"\d+(?:,\d{3})*(?:\.\d+)?"
_day = r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?"
_units = {
    "kg": "kilogram",
    "g": "gram",
    "km": "kilometer",
    "cm": "centimeter",
    "mm": "millimeter",
    "m": "meter",
    "mg": "milligram",
    "ml": "milliliter",
}
_currency = {"$": ("dollar", "cent"), "€": ("euro", "cent"), "£": ("pound", "penny")}


def _words(value):
    return _numbers.number_to_words(value, andword="").replace(",", "")


def _quantity(value, unit):
    count = Decimal(str(value).replace(",", ""))
    return f"{_words(value)} {_numbers.plural_noun(unit, count)}"


def _money(match):
    major, minor = _currency[match[1]]
    whole, _, fraction = match[2].replace(",", "").partition(".")
    cents = int(fraction.ljust(2, "0"))
    parts = []
    if int(whole) or not cents:
        parts.append(_quantity(int(whole), major))
    if cents:
        parts.append(
            f"{_words(cents)} pence"
            if minor == "penny" and cents > 1
            else _quantity(cents, minor)
        )
    return " and ".join(parts)


def _ordinal(day):
    return _words(_numbers.ordinal(int(re.match(r"\d+", day)[0])))


def _year(year):
    year = int(year)
    if 1100 <= year < 2000 or 2010 <= year < 2100:
        return (
            _numbers.number_to_words(year, group=2, zero="oh")
            .replace(", oh oh", " hundred")
            .replace(",", "")
        )
    return _words(year)


def _roman(match):
    prefix, numeral = match.groups()
    values = {"I": 1, "V": 5, "X": 10, "L": 50}
    digits = [values[c] for c in numeral]
    value = sum(-a if a < b else a for a, b in zip(digits, digits[1:] + [0]))
    if prefix.lower().startswith(("world war", "chapter", "part", "volume")):
        return f"{prefix} {_words(value)}"
    return f"{prefix} the {_ordinal(str(value))}"


def _clock(match):
    hour, minute = match.groups()
    if minute == "00":
        return _words(int(hour)) + " o'clock"
    separator = " oh " if minute.startswith("0") else " "
    return _words(int(hour)) + separator + _words(int(minute))


def _expand_dates(text):
    text = re.sub(
        r"\b(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])/(\d{4})\b",
        lambda m: f"{month_name[int(m[1])]} {m[2]}, {m[3]}",
        text,
    )
    text = re.sub(
        rf"\b({_day})\s+({_month})\b",
        lambda m: f"the {_ordinal(m[1])} of {m[2]}",
        text,
        flags=re.I,
    )
    text = re.sub(
        rf"\b({_month})\s+({_day})\b(?:,?\s+(\d{{4}})\b)?",
        lambda m: f"{m[1]} {_ordinal(m[2])}" + (" " + _year(m[3]) if m[3] else ""),
        text,
        flags=re.I,
    )
    return re.sub(
        rf"\b(in|since|until|during|{_month})\s+(1[1-9]\d{{2}}|20\d{{2}})\b(?![.,]\d)",
        lambda m: m[1] + " " + _year(m[2]),
        text,
        flags=re.I,
    )


def normalize_text(text):
    text = text.translate(_punctuation)
    text = "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )
    text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", _clock, text)
    text = re.sub(
        r"\b(version\s+)(\d+(?:\.\d+)+)",
        lambda m: m[1] + " point ".join(_words(int(part)) for part in m[2].split(".")),
        text,
        flags=re.I,
    )
    text = expand_abbreviations(text)
    text = re.sub(
        r"\b(World War|Chapter|Part|Volume|Louis|Henry|Elizabeth|George|Charles) "
        r"(?=[IVXL]+\b)(L?X{0,3}(?:IX|IV|V?I{0,3}))\b",
        _roman,
        text,
    )

    text = re.sub(r"\b(?:[A-Z]\.)+[A-Z]\b\.?|\b[A-Z]{2,6}\b", _abbreviation, text)
    text = re.sub(
        r"\b([A-Z])\.(?=\s+[A-Z][a-zA-Z.])",
        lambda m: _letter_names[m[1].lower()],
        text,
    )
    text = re.sub(r"([$€£])\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)(?!\d|\.\d)", _money, text)
    text = re.sub(rf"({_amount})\s*%", lambda m: _words(m[1]) + " percent", text)
    text = re.sub(
        rf"({_amount})\s*({'|'.join(_units)})\b",
        lambda m: _quantity(m[1], _units[m[2]]),
        text,
    )
    text = _expand_dates(text)
    return re.sub(
        rf"{_amount}(?:st|nd|rd|th)?\b",
        lambda m: _words(m[0].lower()),
        text,
        flags=re.I,
    )


# Не разрываем «nineteen twenty-six», чтобы Tacotron не делал паузу посреди года.
_number_word = "|".join(
    [_words(i) for i in (*range(20), *range(20, 100, 10))]
    + ["hundred", "thousand", "million", "billion", "point", "oh"]
)


def split_phrases(text, max_chars):
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    text = re.sub(
        rf"\b({_number_word}) +(?=(?:{_number_word})\b)",
        lambda m: m[1] + "\u00a0",
        text,
    )
    for sentence in re.split(r"(?<=[.!?;])\s+", text.strip()):
        while len(sentence) > max_chars:
            window = sentence[: max_chars + 1]
            cut = window.rfind(", ") + 1 or window.rfind(" ")
            if cut <= 0:
                cut = sentence.find(" ")
            if cut <= 0:
                break
            yield sentence[:cut].replace("\u00a0", " ")
            sentence = sentence[cut:].lstrip()
        if sentence:
            yield sentence.replace("\u00a0", " ")
