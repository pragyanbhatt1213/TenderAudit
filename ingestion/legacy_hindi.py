"""Display conversion for common Kruti Dev 010 glyphs in BOQs only."""
import re

_GLYPHS = {
    "a":"ं", "c":"ब", "d":"क", "e":"म",
    "b":"इ", "g":"ह", "h":"ी", "i":"प", "j":"र", "k":"ा", "l":"स", "m":"उ",
    "n":"द", "o":"व", "p":"च", "q":"ु", "r":"त", "s":"े", "t":"ज", "u":"न",
    "v":"अ", "w":"ू", "x":"ग", "y":"ल", ";":"य", "vkW":"ऑ", "z":"्र", "A":"।", "B":"ठ", "C":"ब्",
    "D":"क्", "E":"म्", "F":"थ्", "G":"ळ", "H":"भ्", "I":"प्", "J":"श्र",
    "K":"ज्ञ", "L":"स्", "M":"ड", "N":"छ", "O":"व्", "P":"च्", "Q":"फ",
    "R":"त्", "S":"ै", "T":"ज्", "U":"न्", "V":"ट", "W":"ॅ", "X":"ग्", "Y":"ल्",
    "{":"क्ष्", "=":"त्र", "/":"ध्", "?":"घ्", ",":"ए", "@":"/", "]":",", "¼":"(",
    "½":")", "ª":"्र", "0":"०", "ks":"ो", "kS":"ौ", "vk":"आ", "kW":"ॉ",
    "zz":"्र", "vks":"ओ", "vkS":"औ", "Dk":"क", "Fk":"थ", "Hk":"भ", "Ck":"ब",
    "Ek":"म", "Lk":"स", "Rk":"त", "Uk":"न", "Yk":"ल", "Xk":"ग", "{k":"क्ष",
    "/k":"ध", "?k":"घ", "Mª":"ड्र", "á":"ह्य", 
}
_TOKEN = re.compile("|".join(map(re.escape, sorted(_GLYPHS, key=len, reverse=True))))
_CLUSTER = r"[क-ह](?:्[क-ह])*"


def display_cell(raw, font):
    if not re.fullmatch(r"kruti\s*dev\s*010", font or "", re.I) or not re.search("[a-zA-Z]", raw):
        return raw

    def convert(match):
        word = match[0]
        if not re.search("[a-zA-Z]", word):
            return word
        text = _TOKEN.sub(lambda token: _GLYPHS[token[0]], word)
        text = re.sub(r"f(" + _CLUSTER + ")", r"\1ि", text)
        return re.sub("(" + _CLUSTER + r"[ािीुूेैोौं]*)Z", r"र्\1", text)

    return re.sub(r"\S+", convert, raw)

