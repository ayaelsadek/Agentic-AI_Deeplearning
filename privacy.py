"""
privacy.py - personal data never reaches the model.

Shop exports (Salla, Zid, Shopify ...) carry customer names, phones, emails and addresses. The model sees
column samples, the first rows, cleaning suggestions and result tables, so those values must be gone BEFORE
any of that is built. Two layers, no model call:

1. hide_personal(df) at load time: every personal column is replaced by stable pseudonyms
   ("Customer 0001", "phone 0001", "email 0001"). The SAME person keeps the SAME pseudonym, so counting
   customers, repeat buyers and cohorts still works. The real values stay in the returned key, which is
   kept on the user's side only (never put in a prompt, a log or the report).
2. scrub_text(text) on every prompt: emails and phone numbers written inside free text
   ("call me on 0551234567") are masked as a last net.

Detection = the column NAME (English + Arabic) or the VALUES (most look like emails / mobile numbers).
A customer ID number is not personal data here (it is already a pseudonym) and is kept.
"""
import re

import pandas as pd

EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# mobile numbers in the formats a Gulf / Egyptian shop export uses, with spaces or dashes allowed:
# +966 5x, 00966 5x, 05x (Saudi), +20 1x, 01x (Egypt), +971 5x / 05x (UAE), any +country 8-14 digits.
# Plain 9-10 digit numbers (order IDs) are NOT matched unless they start like a mobile number.
_SEP = r"[\s\-]?"
PHONE = re.compile(
    r"(?<![\w.])(?:"
    r"(?:\+|00)(?:966|971|965|974|973|968|962|961|964|212|216|213|218|249|20|44|1)" + _SEP
    + r"\(?\d{1,4}\)?(?:" + _SEP + r"\d{2,4}){2,4}"                                # +966 55 123 4567
    r"|05\d" + _SEP + r"\d{3}" + _SEP + r"\d{4}"                                   # 055 123 4567
    r"|01[0125]" + _SEP + r"\d{4}" + _SEP + r"\d{4}"                               # 010 1234 5678
    r"|9665\d{8}|2001[0125]\d{8}"                                                   # 966551234567
    r")(?![\w.,]\d|\w)")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_AR_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ـ": None})  # أحمد = احمد

# column-name rules. A name column needs a person word ("customer name", "اسم العميل"); "product name" is not one.
_PERSON = r"customer|client|buyer|recipient|receiver|consignee|shipping\s*name|billing\s*name|contact|" \
          r"first\s*name|last\s*name|full\s*name|surname|عميل|العميل|المستلم|مستلم|المشتري|مشتري|الزبون|زبون|المرسل اليه|المرسل إليه"
_NAME = r"name|اسم|الاسم"
_NOT_PERSON = r"product|item|sku|store|shop|company|category|brand|variant|option|city|country|region|file|" \
              r"courier|shipping\s*company|carrier|payment|coupon|منتج|المنتج|صنف|الصنف|متجر|المتجر|فئة|الفئة|" \
              r"تصنيف|ماركة|مدينة|المدينة|دولة|الدولة|شركة|الشحن|الدفع|كوبون|خيار"
_PLACE = r"city|town|district|region|area|province|state|country|zone|neighbou?rhood|مدين|المدينة|الحي|حي\b|منطق|المنطقة|محافظ|" \
         r"دول|الدولة|بلد|مقاطع"
RULES = [  # (kind, name pattern, values must look like)
    # English words need word edges: "hotel" is not "tel", "cancelled" is not "cell", "unzip" is not "zip"
    ("email", r"\be-?mail|البريد|بريد|ايميل|إيميل", None),
    ("phone", r"\bphone|\bmobile\b|\bwhats\s*app|\btel\b|\btelephone|\bcell\b|جوال|الجوال|هاتف|الهاتف|موبايل|"
              r"رقم التواصل|واتس", None),
    # a street address points at one home; a city, district (الحي) or postal area does not, and analysis by place needs it
    ("address", r"\baddress|\bstreet\b|\bbuilding\b|\bapartment\b|العنوان|عنوان|الشارع|شارع|المبنى|رقم المبنى", None),
    ("id_number", r"national\s*id|iqama|passport|id\s*number|الهوية|هوية|الإقامة|الاقامة|جواز|رقم الهوية|الرقم القومي", None),
    ("ip", r"\bip\b|ip\s*address|user\s*agent", None),
]
LABEL = {"name": "Customer", "email": "email", "phone": "phone", "address": "address", "id_number": "ID",
         "ip": "ip", "card": "card"}


def _norm_name(c) -> str:
    return re.sub(r"[_\-.]+", " ", str(c)).strip().lower()


def _text_share(s: pd.Series, pattern: re.Pattern, rows: int = 500) -> float:
    v = s.dropna().astype(str).str.strip().head(rows)
    v = v[v != ""]
    if v.empty:
        return 0.0
    return float(v.map(lambda x: bool(pattern.fullmatch(x.translate(_AR_DIGITS)))).mean())


def _values_fit(kind: str, s: pd.Series, rows: int = 500) -> bool:
    """a name match is confirmed by the values: phones hold 7+ digits, emails an @, names and addresses vary"""
    v = s.dropna().astype(str).str.strip().head(rows)
    v = v[v != ""]
    if v.empty:
        return False
    digits = v.map(lambda x: len(re.sub(r"\D", "", x.translate(_AR_DIGITS))))
    if kind == "phone":
        return bool((digits >= 7).mean() >= 0.5)
    if kind == "id_number":
        return bool((digits >= 8).mean() >= 0.5)
    if kind == "email":
        return bool(v.str.contains("@", regex=False).mean() >= 0.5)
    if kind == "ip":
        return bool(v.str.contains(r"\d{1,3}(?:\.\d{1,3}){3}|:", regex=True).mean() >= 0.5)
    if kind in ("name", "address"):  # free text that differs from row to row, not yes / no or a few categories
        if pd.api.types.is_numeric_dtype(s):
            return False
        return bool(v.nunique() >= 20 or v.nunique() >= 0.3 * len(v))
    return True


def personal_columns(df: pd.DataFrame) -> dict:
    """{column: {"kind", "why"}} for every column that holds personal data. No model call."""
    out = {}
    for c in df.columns:
        name = _norm_name(c)
        s = df[c]
        kind, why = None, ""
        for k, pat, _ in RULES:
            if k == "address" and re.search(_PLACE, name):
                continue  # "City / district", "shipping city": an area, not a home
            if re.search(pat, name):
                kind, why = k, f"column name '{c}'"
                break
        if kind is None and re.search(_NAME, name) and re.search(_PERSON, name) and not re.search(_NOT_PERSON, name):
            kind, why = "name", f"column name '{c}'"
        if kind is None and name in ("name", "الاسم", "اسم", "full name", "الاسم الكامل", "الاسم بالكامل"):
            kind, why = "name", f"column name '{c}'"
        if kind is None and not pd.api.types.is_numeric_dtype(s):
            if _text_share(s, EMAIL) >= 0.5:
                kind, why = "email", "most values are email addresses"
            elif _text_share(s, PHONE) >= 0.5:
                kind, why = "phone", "most values are mobile numbers"
        if kind and not _values_fit(kind, s):  # "PhoneService" (Yes / No) is not a phone number
            kind = None
        if kind:
            out[c] = {"kind": kind, "why": why}
    return out


def _key_value(v):
    """the same person written twice ("Ali  Hassan", "ali hassan", "+966 55 123 4567", "0551234567")
    gets one pseudonym"""
    t = str(v).translate(_AR_DIGITS).translate(_AR_LETTERS).strip().lower()
    t = re.sub(r"\s+", " ", t)
    digits = re.sub(r"\D", "", t)
    if len(digits) >= 8 and len(digits) >= 0.7 * len(re.sub(r"\s", "", t)):  # a phone number
        for cc in ("00966", "966", "0020", "20", "00971", "971"):
            if digits.startswith(cc) and len(digits) - len(cc) >= 9:
                digits = digits[len(cc):]
                break
        return digits.lstrip("0")
    return t


def hide_personal(df: pd.DataFrame, columns: dict = None) -> tuple:
    """(safe_df, info). Personal columns hold pseudonyms in safe_df; blanks stay blank.
    info = {"columns": {col: kind}, "key": {col: {pseudonym: real value}}} - the key is for the user only."""
    columns = personal_columns(df) if columns is None else columns
    safe = df.copy()
    key = {}
    for c, meta in columns.items():
        kind = meta["kind"] if isinstance(meta, dict) else meta
        s = df[c]
        filled = s.notna() & (s.astype(str).str.strip() != "")
        k = s[filled].map(_key_value)
        codes = {v: i + 1 for i, v in enumerate(pd.unique(k))}
        width = max(4, len(str(len(codes))))
        label = LABEL.get(kind, kind)
        pseudo = k.map(lambda v: f"{label} {codes[v]:0{width}d}")
        new = pd.Series(pd.NA, index=s.index, dtype=object)
        new[filled] = pseudo
        safe[c] = new
        key[c] = {p: str(r) for p, r in zip(pseudo, s[filled])}
    return safe, {"columns": {c: (m["kind"] if isinstance(m, dict) else m) for c, m in columns.items()},
                  "why": {c: m.get("why", "") for c, m in columns.items() if isinstance(m, dict)}, "key": key}


def scrub_text(text: str) -> str:
    """the last net on every prompt: emails and mobile numbers inside free text are masked"""
    if not text:
        return text
    text = EMAIL.sub("[email]", text)
    latin = text.translate(_AR_DIGITS)  # one character for one: the spans match the original text
    for m in reversed(list(PHONE.finditer(latin))):
        if len(re.sub(r"\D", "", m.group())) < 9:
            continue
        text = text[:m.start()] + "[phone]" + text[m.end():]
    return text


def summary(info: dict) -> str:
    """one line for the user: which columns were hidden and why"""
    cols = info.get("columns") or {}
    if not cols:
        return "No personal-data columns found."
    parts = [f"{c} ({k})" for c, k in cols.items()]
    return ("Hidden before anything is sent to the model, replaced by stable labels: " + ", ".join(parts) + ".")
