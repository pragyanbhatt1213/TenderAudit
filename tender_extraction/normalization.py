"""
normalization.py — Bilingual text normalization and OCR artifact cleaning.

Cleans Hindi / English bilingual slash-separated headers common in Indian government
tenders (e.g., 'बिड संख्या / Bid Number' -> 'Bid Number', 'बयाना राशि / EMD Amount' -> 'EMD Amount'),
normalizes OCR punctuation and whitespace noise for BM25 indexing and rapidfuzz grounding,
while preserving original text citations for auditability.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from typing import Optional, Union


# Matches Devanagari characters: Unicode range U+0900 to U+097F
_DEVANAGARI_RANGE = r"\u0900-\u097F"

# Matches bilingual slash patterns where one side has Devanagari and the other has Latin text
# e.g., 'बिड संख्या / Bid Number' or 'Bid Number / बिड संख्या'
# Use raw range (without outer brackets) inside character classes to avoid nested-bracket bugs.
_DEVANAGARI_SLASH_ENGLISH = re.compile(
    rf"(?:[{_DEVANAGARI_RANGE}]+(?:\s+[{_DEVANAGARI_RANGE}]+)*)\s*[/\\|]\s*([A-Za-z0-9][A-Za-z0-9\s\-_.()]+)",
    re.UNICODE,
)
_ENGLISH_SLASH_DEVANAGARI = re.compile(
    rf"([A-Za-z0-9][A-Za-z0-9\s\-_.()]+)\s*[/\\|]\s*(?:[{_DEVANAGARI_RANGE}]+(?:\s+[{_DEVANAGARI_RANGE}]+)*)",
    re.UNICODE,
)

# Common OCR noise characters and bullet artifacts
_NOISE_CHARS = re.compile(r"[\uf0b7\u2022\u25cf\u25aa\u25ab~`]+", re.UNICODE)


def normalize_bilingual_text(text: str) -> str:
    """
    Normalize bilingual tender headers and text for retrieval and grounding.

    Transformations:
      1. Replaces 'Hindi / English' or 'English / Hindi' bilingual pairs with the English counterpart.
      2. Replaces broken bullet symbols and scanner noise with standard whitespace.
      3. Normalizes repeated punctuation and excessive whitespace.
    """
    if not text:
        return ""

    cleaned = text

    cleaned = _DEVANAGARI_SLASH_ENGLISH.sub(r"\1", cleaned)
    cleaned = _ENGLISH_SLASH_DEVANAGARI.sub(r"\1", cleaned)

    cleaned = _NOISE_CHARS.sub(" ", cleaned)

    cleaned = re.sub(r"\s+[|/]\s+", " ", cleaned)

    cleaned = re.sub(r"([.,:;!?])\1+", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)

    return cleaned.strip()


_INR_PREFIXES = re.compile(
    r"(?:₹|\bINR\b|\bRs\.?|\bRupees?|रुपये|रुपए|रुपया|रुपयों|रूपये|रू0?|रु(?:0(?=\s)|\.)?)",
    re.IGNORECASE,
)
_NUMERIC_AMOUNT = re.compile(
    r"^(?P<number>(?:\d{1,2}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?)\s*(?P<scale>[A-Za-z]+|[\u0900-\u097f]+)?$",
    re.IGNORECASE,
)
_AMOUNT_SCALES = {
    "thousand": 1_000,
    "thousands": 1_000,
    "k": 1_000,
    "हजार": 1_000,
    "हज़ार": 1_000,
    "लाख": 100_000,
    "लाखों": 100_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "l": 100_000,
    "hundred": 100,
    "सौ": 100,
    "शत": 100,
    "करोड़": 10_000_000,
    "करोड": 10_000_000,
    "करोड़": 10_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "cr": 10_000_000,
}
_AMOUNT_SCALES = {key.casefold(): value for key, value in _AMOUNT_SCALES.items()}
_NUMBER_WORDS = {
    "zero": 0, "shunya": 0, "शून्य": 0,
    "one": 1, "एक": 1,
    "two": 2, "दो": 2,
    "three": 3, "तीन": 3,
    "four": 4, "चार": 4,
    "five": 5, "पांच": 5, "पाँच": 5,
    "six": 6, "छह": 6, "छः": 6, "छे": 6,
    "seven": 7, "सात": 7,
    "eight": 8, "आठ": 8,
    "nine": 9, "नौ": 9,
    "ten": 10, "दस": 10,
    "eleven": 11, "ग्यारह": 11,
    "twelve": 12, "बारह": 12,
    "thirteen": 13, "तेरह": 13,
    "fourteen": 14, "चौदह": 14,
    "fifteen": 15, "पंद्रह": 15, "पन्द्रह": 15,
    "sixteen": 16, "सोलह": 16,
    "seventeen": 17, "सत्रह": 17,
    "eighteen": 18, "अठारह": 18,
    "nineteen": 19, "उन्नीस": 19,
    "twenty": 20, "बीस": 20,
    "इक्कीस": 21, "बाईस": 22, "तेईस": 23, "चौबीस": 24, "पच्चीस": 25,
    "छब्बीस": 26, "सत्ताईस": 27, "अट्ठाईस": 28, "उनतीस": 29,
    "thirty": 30, "तीस": 30,
    "इकतीस": 31, "बत्तीस": 32, "तैंतीस": 33, "चौंतीस": 34, "पैंतीस": 35,
    "छत्तीस": 36, "सैंतीस": 37, "अड़तीस": 38, "अड़तीस": 38, "उनतालीस": 39,
    "forty": 40, "चालीस": 40,
    "इकतालीस": 41, "बयालीस": 42, "तैंतालीस": 43, "चवालीस": 44,
    "पैंतालीस": 45, "छियालीस": 46, "सैंतालीस": 47, "अड़तालीस": 48,
    "उनचास": 49,
    "fifty": 50, "पचास": 50,
    "इक्यावन": 51, "बावन": 52, "तिरपन": 53, "चौवन": 54, "पचपन": 55,
    "छप्पन": 56, "सत्तावन": 57, "अट्ठावन": 58, "उनसठ": 59,
    "sixty": 60, "साठ": 60,
    "इकसठ": 61, "बासठ": 62, "तिरसठ": 63, "चौंसठ": 64, "पैंसठ": 65,
    "छियासठ": 66, "सड़सठ": 67, "अड़सठ": 68, "उनहत्तर": 69,
    "seventy": 70, "सत्तर": 70,
    "इकहत्तर": 71, "बहत्तर": 72, "तिहत्तर": 73, "चौहत्तर": 74,
    "पचहत्तर": 75, "छिहत्तर": 76, "सतहत्तर": 77, "अठहत्तर": 78,
    "उन्नासी": 79,
    "eighty": 80, "अस्सी": 80,
    "इक्यासी": 81, "बयासी": 82, "तिरासी": 83, "चौरासी": 84,
    "पचासी": 85, "छियासी": 86, "सतासी": 87, "अट्ठासी": 88,
    "नवासी": 89,
    "ninety": 90, "नब्बे": 90,
    "इक्यानवे": 91, "बानवे": 92, "तिरानवे": 93, "चौरानवे": 94,
    "पंचानवे": 95, "छियानवे": 96, "सतानवे": 97, "अट्ठानवे": 98,
    "निन्यानवे": 99,
}
_IGNORED_AMOUNT_WORDS = {
    "and", "only", "rupee", "rupees", "amount", "emd", "turnover",
    "annual", "average", "avg", "minimum", "required", "bid", "earnest",
    "money", "security", "deposit", "राशि", "मात्र", "केवल", "बयाना",
    "धरोहर", "टर्नओवर", "न्यूनतम", "ईएमडी", "इएमडी", "बोली", "सुरक्षा",
    "जमानत", "वार्षिक", "औसत", "मूल्य",
}
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_INDIAN_STATE_ALIASES = {
    "Andhra Pradesh": (
        "andhra pradesh", "visakhapatnam", "vizag", "vijayawada", "guntur",
        "tirupati", "kurnool",
    ),
    "Arunachal Pradesh": ("arunachal pradesh", "itanagar", "tawang"),
    "Assam": ("assam", "guwahati", "dibrugarh", "silchar", "jorhat"),
    "Bihar": ("bihar", "patna", "gaya", "muzaffarpur", "bhagalpur", "darbhanga"),
    "Chhattisgarh": ("chhattisgarh", "raipur", "durg", "bhilai", "korba"),
    "Goa": ("goa", "panaji", "margao", "vasco da gama"),
    "Gujarat": (
        "gujarat", "ahmedabad", "surat", "vadodara", "rajkot", "gandhinagar",
        "bhavnagar", "jamnagar",
    ),
    "Haryana": (
        "haryana", "gurugram", "gurgaon", "faridabad", "ambala", "hisar",
        "rohtak", "karnal", "panipat", "sonipat", "yamunanagar", "panchkula",
    ),
    "Himachal Pradesh": (
        "himachal pradesh", "shimla", "manali", "dharamshala", "kangra", "mandi",
        "solan", "kullu", "chamba", "una", "hamirpur",
    ),
    "Jharkhand": ("jharkhand", "ranchi", "jamshedpur", "dhanbad", "bokaro"),
    "Karnataka": (
        "karnataka", "bengaluru", "bangalore", "mysuru", "mysore", "mangaluru",
        "mangalore", "hubballi", "belagavi",
    ),
    "Kerala": (
        "kerala", "kochi", "cochin", "thiruvananthapuram", "trivandrum",
        "kozhikode", "calicut", "thrissur", "kollam",
    ),
    "Madhya Pradesh": (
        "madhya pradesh", "bhopal", "indore", "gwalior", "jabalpur", "ujjain",
        "rewa", "sagar",
    ),
    "Maharashtra": (
        "maharashtra", "mumbai", "pune", "nagpur", "thane", "nashik", "kolhapur",
        "aurangabad", "chhatrapati sambhajinagar",
    ),
    "Manipur": ("manipur", "imphal"),
    "Meghalaya": ("meghalaya", "shillong"),
    "Mizoram": ("mizoram", "aizawl"),
    "Nagaland": ("nagaland", "kohima", "dimapur"),
    "Odisha": ("odisha", "orissa", "bhubaneswar", "cuttack", "rourkela", "puri"),
    "Punjab": (
        "punjab", "ludhiana", "amritsar", "jalandhar", "patiala", "bathinda",
        "mohali", "gurdaspur", "hoshiarpur",
    ),
    "Rajasthan": (
        "rajasthan", "jodhpur", "jaipur", "jaisalmer", "bikaner", "udaipur",
        "ajmer", "kota",
    ),
    "Sikkim": ("sikkim", "gangtok", "namchi"),
    "Tamil Nadu": (
        "tamil nadu", "chennai", "coimbatore", "madurai", "tiruchirappalli",
        "trichy", "salem", "tirunelveli",
    ),
    "Telangana": ("telangana", "hyderabad", "warangal", "karimnagar", "nizamabad"),
    "Tripura": ("tripura", "agartala"),
    "Uttar Pradesh": (
        "uttar pradesh", "baghpat", "lucknow", "noida", "ghaziabad", "varanasi",
        "kanpur", "agra", "prayagraj", "allahabad", "gorakhpur", "meerut",
    ),
    "Uttarakhand": (
        "uttarakhand", "uttaranchal", "garhwal", "gadhwal", "tehri", "bhagirathi",
        "dehradun", "rishikesh", "haridwar", "chamoli", "nainital", "almora",
        "pithoragarh", "uttarkashi", "rudraprayag", "bageshwar", "champawat",
        "udham singh nagar",
    ),
    "West Bengal": (
        "west bengal", "kolkata", "howrah", "darjeeling", "siliguri", "asansol",
    ),
    "Andaman and Nicobar Islands": (
        "andaman and nicobar islands", "andaman", "port blair",
    ),
    "Chandigarh": ("chandigarh",),
    "Dadra and Nagar Haveli and Daman and Diu": (
        "dadra and nagar haveli and daman and diu", "daman", "silvassa",
    ),
    "Delhi": ("nct of delhi", "new delhi", "delhi"),
    "Jammu and Kashmir": (
        "jammu and kashmir", "jammu", "srinagar", "anantnag", "baramulla",
    ),
    "Ladakh": ("ladakh", "leh", "kargil"),
    "Lakshadweep": ("lakshadweep", "kavaratti"),
    "Puducherry": ("puducherry", "pondicherry"),
}
def _compile_state_alias(alias: str) -> re.Pattern[str]:
    escaped_alias = re.escape(alias).replace(r"\ ", r"\s+")
    return re.compile(rf"(?<!\w){escaped_alias}(?!\w)", re.IGNORECASE)


_STATE_ALIAS_PATTERNS = tuple(
    (
        _compile_state_alias(alias),
        state,
    )
    for state, aliases in _INDIAN_STATE_ALIASES.items()
    for alias in sorted(aliases, key=len, reverse=True)
)


def _rounded_amount(value: Decimal) -> Optional[int]:
    if not value.is_finite() or value < 0:
        return None
    try:
        return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    except InvalidOperation:
        return None


def _parse_number_words(text: str) -> Optional[int]:
    words = re.findall(r"[A-Za-z]+|[\u0900-\u097f]+|\d+", text.casefold())
    if not words or all(word.isdigit() for word in words):
        return None

    total = 0
    current = 0
    parsed_any = False
    for word in words:
        if word in _IGNORED_AMOUNT_WORDS:
            continue
        if word in _NUMBER_WORDS:
            current += _NUMBER_WORDS[word]
            parsed_any = True
            continue
        if word.isdigit():
            current += int(word)
            parsed_any = True
            continue
        scale = _AMOUNT_SCALES.get(word)
        if scale is not None:
            if scale == 100:
                current = max(current, 1) * scale
            else:
                total += max(current, 1) * scale
                current = 0
            parsed_any = True
            continue
        return None
    return total + current if parsed_any else None


def parse_inr_amount(
    raw_text: Union[str, int, float, None],
) -> Optional[int]:
    """Parse common Indian rupee numerals and Hindi/English number words."""
    if raw_text is None or isinstance(raw_text, bool):
        return None
    if isinstance(raw_text, (int, float)):
        try:
            return _rounded_amount(Decimal(str(raw_text)))
        except InvalidOperation:
            return None

    text = raw_text.translate(_DEVANAGARI_DIGITS).strip()
    if not text:
        return None
    text = _INR_PREFIXES.sub(" ", text)
    text = re.sub(r"(?i)\b(?:only|rupees?)\b", " ", text)
    text = re.sub(r"(?:/-|/−|/)\s*$", "", text)
    text = text.strip().casefold()
    for label in sorted(_IGNORED_AMOUNT_WORDS, key=len, reverse=True):
        text = re.sub(
            rf"(?<![A-Za-z0-9\u0900-\u097f]){re.escape(label)}"
            rf"(?![A-Za-z0-9\u0900-\u097f])",
            " ",
            text,
        )
    text = re.sub(r"[:;]", " ", text).strip()

    match = _NUMERIC_AMOUNT.fullmatch(text)
    if match:
        number = match.group("number")
        scale_word = (match.group("scale") or "").casefold()
        if "," in number and not (
            re.fullmatch(r"\d{1,3}(?:,\d{3})+", number.split(".")[0])
            or re.fullmatch(r"\d{1,2}(?:,\d{2})*,\d{3}", number.split(".")[0])
        ):
            return None
        try:
            amount = Decimal(number.replace(",", ""))
        except InvalidOperation:
            return None
        if scale_word:
            scale = _AMOUNT_SCALES.get(scale_word)
            if scale is None:
                return None
            amount *= scale
        return _rounded_amount(amount)

    word_text = re.sub(r"[₹,.:;()]", " ", text)
    word_text = re.sub(r"[-/]+", " ", word_text)
    return _parse_number_words(word_text)


def normalize_indian_state(value: Optional[str]) -> Optional[str]:
    """Map Indian state names and common district/city references to a state."""
    if value is None:
        return None
    text = " ".join(str(value).casefold().split())
    if not text or text in {
        "not found",
        "not_found",
        "not specifically mentioned",
        "not explicitly mentioned",
        "not mentioned",
        "n/a",
    }:
        return None
    for pattern, state in _STATE_ALIAS_PATTERNS:
        if pattern.search(text):
            return state
    return None
