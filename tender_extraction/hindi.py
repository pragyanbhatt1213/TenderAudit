"""Conservative extraction from bilingual tender notices. Keep quotes verbatim."""
from datetime import datetime
import re

from .normalization import parse_inr_amount

_MONTHS = {
    word: i for i, group in enumerate((
        "जनवरी", "फरवरी फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई",
        "अगस्त", "सितंबर सितम्बर", "अक्टूबर", "नवम्बर नवंबर", "दिसम्बर दिसंबर",
    ), 1) for word in group.split()
}
_DATE = rf"(\d{{1,2}})(?:[./-](\d{{1,2}})[./-]|\s+({'|'.join(_MONTHS)})[,]?\s+)(\d{{4}})"
_TIME = r"(?:(सांय|सायं|अपराह्न|अपरान्ह|पूर्वान्ह|पूर्वाह्न)\s+)?(\d{1,2})[:.](\d{2})(?!\d)"
_SCHEDULE = (
    ("submission_deadline", r"निविदा[- ]?दाताओं से दिनांक\s+", r"\s+(?:को\s+)?", r"\s+बजे तक"),
    ("submission_deadline", r"अपलोड करने की अंतिम तिथि[^0-9]{0,24}", r"[\s|.A-Za-zह]{1,14}", r"\s+बजे"),
    ("pre_bid_meeting", r"प्री[- ]?बिड[^\d]{0,24}", r"[\s|.]{1,10}", ""),
    ("physical_submission_deadline", r"निविदा शुल्क[^\d]{0,24}", r".{1,70}?मूल प्रति[^\d]{0,20}?", r"\s+बजे"),
    ("bid_opening_date", r"तकनीकी निविदा खोले जाने की[^\d]{0,32}", r"[\s|.]{1,10}", r"\s+बजे"),
)
_NOTICE = re.compile(r"संशोधन\s*पत्र|corrigendum\s*[-:]\s*\d", re.I)
_MONEY = r"([\d,]+(?:\.\d+)?(?:\s*(?:लाख|करोड़|करोड))?)(?![\d,.]|\s*%)"
_RULES = (
    ("annual_turnover", r"(?:प्रतिवर्ष|प्रत्येक वर्ष)\s+न्यूनतम\s+टर्न\s*ओवर\s*(?:रू0?|रु\.?|रैं|हैं|₹|Rs\.?|[A-Z])?\s*" + _MONEY, parse_inr_amount),
    ("tender_fee", r"आवेदन हेतु शुल्क[^=]{1,60}GST\s*=\s*(?:Rs\.?|₹|रू)?\s*" + _MONEY, parse_inr_amount),
    ("performance_security_pct", r"धनराशि का\s+(\d{1,2})\s*प्रतिशत\s+की\s+(?:(?!प्रतिशत).){0,180}?कार्य\S* प्रतिभूति", int),
    ("experience_window_years", r"विगत\s+(\d{1,2})\s+वर्षों?\s+(?:में|का)\s+अनुभव", int),
    ("corrigendum_number", r"Corrigendum\s*[-:]\s*(\d+)\b", int),
)


def notice_fields(text):
    for key, pattern, convert in _RULES:
        for m in re.finditer(pattern, text, re.I):
            value = convert(m[1])
            if value is not None and value > 0:
                yield key, value, m[0]
    for key, label, gap, end in _SCHEDULE:
        for m in re.finditer(label + _DATE + gap + _TIME + end, text):
            day, month, name, year, period, hour, minute = m.groups()
            hour = int(hour)
            if period and not period.startswith("पूर्व") and 0 < hour < 12:
                hour += 12
            try:
                dt = datetime(int(year), int(month) if month else _MONTHS[name], int(day), hour, int(minute))
            except ValueError:
                continue
            yield key, dt.strftime("%d-%m-%Y %H:%M:%S"), m[0]


def needs_schedule_retry(text):
    if "निविदा" not in text or "अपलोड" not in text or not _NOTICE.search(text):
        return False
    keys = {key for key, _, _ in notice_fields(" ".join(text.split()))}
    return not {"submission_deadline", "bid_opening_date", "physical_submission_deadline"} <= keys


def notice_pages(pages):
    return [i for i, text in enumerate(pages, 1) if _NOTICE.search(text[:1500]) and "निविदा" in text]



def extraction_gaps(pages, evidence, notices):
    fields = {e["field"] for e in evidence if not e.get("conflict")}
    text = " ".join(pages)
    gaps = []
    if notices:
        gaps.append("Check the revised schedule against the original tender and any earlier notices.")
    for signal, key in (("टर्नओवर", "annual_turnover"), ("धरोहर", "emd_amount"),
                        ("आवेदन हेतु शुल्क", "tender_fee"), ("प्री-बिड", "pre_bid_meeting"),
                        ("अपलोड करने की अंतिम", "submission_deadline")):
        if signal in text and key not in fields:
            gaps.append(f"Verify {key.replace('_', ' ')} in the source.")
    if "अनुभव" in text and "एक कार्य" in text and "दो अलग" in text:
        gaps.append("Review alternative contract counts and amounts for similar work.")
    return gaps
