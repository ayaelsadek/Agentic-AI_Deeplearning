"""
column_words.py - ONE bilingual (English + Arabic) list of what a column NAME says it holds.

Every check that reads column names uses this, so a check never works in English only (Saudi sa01: the
price check looked for "price" / "quantity" and never saw السعر / عدد العقارات, so a deal price was
multiplied by the number of properties: 111 billion instead of 70.6 billion).

Arabic names are normalised first: no diacritics or tatweel, أ إ آ -> ا, ة -> ه, ى -> ي, and "ال" at the
start of a word is optional in every pattern. English is lower case, with _ - . read as spaces, and a
camelCase name is split ("unitPrice" -> "unit price").

Kinds
  qty      units of the SAME thing on the row (quantity, qty, units, pieces, الكمية, عدد القطع)
  count    any "number of" column (number_of_rooms, n_items, عدد الغرف, عدد العقارات): broader than qty.
           Only for checks that PROTECT (never multiply a total by it), never for "this is the quantity"
  price    a price or an amount of money on the row (price, amount, cost, value, السعر, المبلغ, القيمه)
  total    a total of a line or an order (total, revenue, sales, الاجمالي, المجموع, المبيعات)
  unit     the price of ONE unit (unit price, price per, سعر الوحده, سعر المتر)
  item     what was sold or counted (item, product, sku, المنتج, الصنف, البند)
  id       an identifier (id, code, number, رقم, كود, الرمز)
  money    any money column (price, total, cost, revenue, profit, الربح, التكلفه ...)
Each kind has NOT words that rule it out ("price per unit" is not a total, "total quantity" is not money).
"""
import re

_AR_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ـ": ""})
_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670]")


def norm(col) -> str:
    """the column name as the patterns read it"""
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(col))         # unitPrice -> unit Price
    s = _DIACRITICS.sub("", s).translate(_AR_MAP).lower()
    return re.sub(r"\s+", " ", re.sub(r"[_\-.:/()\[\]]+", " ", s)).strip()


A = r"(?:ال)?"  # the optional Arabic article
B = r"(?:^|(?<=[\s#]))"  # start of a word
E = r"(?=$|\s)"  # end of a word

WORDS = {
    "qty": [r"\bquantit", r"\bqty\b", r"\bunits?\b(?! price| cost| value)", r"\bpieces?\b", r"\bpcs\b",
            rf"{B}{A}كميه{E}", rf"{B}{A}كميات{E}", r"عدد (?:ال)?(?:قطع|وحدات|حبات|عبوات|اصناف|منتجات)", rf"{B}{A}عدد{E}$"],
    "count": [r"\bnumber of\b", r"\bnum of\b", r"\bno of\b", r"^(?:n|num|nb|cnt) ", r"\bcount\b", r"(?<![su])s (?:number|no|num)$",
              rf"{B}عدد\b", rf"{B}{A}عدد{E}"],
    "price": [r"\bprice", r"\bamount\b", r"\bcost\b", r"\bcharges?\b", r"\bvalue\b", r"\bfare\b", r"\bfee\b", r"\brent\b",
              rf"{B}{A}سعر{E}", rf"{B}{A}اسعار{E}", rf"{B}{A}مبلغ{E}", rf"{B}{A}قيمه{E}", rf"{B}{A}تكلفه{E}",
              rf"{B}{A}ثمن{E}", rf"{B}{A}اجره{E}", rf"{B}{A}ايجار{E}", rf"{B}{A}رسوم{E}"],
    "total": [r"\btotal\b", r"\brevenue\b", r"\bsales\b", r"\bturnover\b", r"\bsubtotal\b", r"\bgross\b", r"\bnet\b",
              rf"{B}{A}اجمالي{E}", rf"{B}{A}مجموع{E}", rf"{B}{A}مبيعات{E}", rf"{B}{A}ايرادات?{E}", rf"{B}{A}صافي{E}"],
    "unit": [r"\bunit (?:price|cost|value)", r"\bprice (?:per|each)", r"\bper (?:unit|item|piece)", r"\beach\b",
             rf"سعر {A}(?:وحده|قطعه|حبه|متر|منتج)", r"للوحده|للقطعه|للمتر", r"\bper (?:m2|sqm|sq m|meter|metre)"],
    "item": [r"\bitem", r"\bproduct", r"\bsku\b", r"\bdescription\b", r"\bstock ?code\b", r"\bmenu\b", r"\barticle\b",
             r"\bmodel\b", rf"{B}{A}منتجا?ت?{E}", rf"{B}{A}صنف{E}", rf"{B}{A}اصناف{E}", rf"{B}{A}بند{E}", rf"{B}{A}سلعه{E}",
             rf"اسم {A}(?:منتج|صنف|سلعه)"],
    "id": [r"\bid\b", r"\bids\b", r"\bcode\b", r"\b(?:no|number|num|nbr)$", r"#", r"\bzip\b", r"\bpostal\b", r"\bsku\b",
           rf"{B}رقم\b", rf"{B}{A}كود{E}", rf"{B}{A}رمز{E}", rf"{B}{A}معرف{E}", r"هويه"],
    "money": [r"\bprice", r"\bamount\b", r"\bcost\b", r"\bcharges?\b", r"\bbalance\b", r"\bspend", r"\bbudget\b", r"\brevenue\b", r"\bsales\b", r"\bprofit\b", r"\bincome\b",
              r"\bsalary\b", r"\bwage\b", r"\bfee\b", r"\bfare\b", r"\brent\b", r"\btotal\b(?! (?:qty|quantity|units|count))",
              rf"{B}{A}سعر{E}", rf"{B}{A}مبلغ{E}", rf"{B}{A}قيمه{E}", rf"{B}{A}تكلفه{E}", rf"{B}{A}ربح{E}", rf"{B}{A}ارباح{E}",
              rf"{B}{A}راتب{E}", rf"{B}{A}رواتب{E}", rf"{B}{A}ايراد", rf"{B}{A}مبيعات{E}", rf"{B}{A}اجمالي{E}", rf"{B}{A}دخل{E}",
              rf"{B}{A}ايجار{E}", rf"{B}{A}رسوم{E}"],
}
NOT = {
    "qty": r"price|cost|amount|value|سعر|مبلغ|قيمه|تكلفه",
    "count": r"price|cost|amount|value|سعر|مبلغ|قيمه|تكلفه|account",
    "price": r"\bqty\b|quantit|\bcount|\bnumber of|كميه|عدد|\bid\b|رقم|code|كود|percent|%|نسبه|rate\b",
    "total": r"\bqty\b|quantit|\bcount|units|كميه|عدد|percent|%|نسبه",
    "unit": r"",
    "item": r"price|qty|quantit|\bcount|total|amount|سعر|كميه|عدد|اجمالي|مبلغ|\bid$|رقم",
    "id": r"date|time|amount|total|price|\bcount|qty|quantit|تاريخ|سعر|مبلغ|اجمالي|عدد|كميه|phone ?service|valid|paid",
    "money": r"\bqty\b|quantit|\bcount|units|كميه|عدد|percent|%|نسبه|rate\b|\bid\b|رقم|code|كود",
}
_RX = {k: re.compile("|".join(v), re.IGNORECASE) for k, v in WORDS.items()}
_NOT = {k: re.compile(v, re.IGNORECASE) for k, v in NOT.items() if v}


def says(kind: str, col) -> bool:
    """the column NAME says it is this kind (English or Arabic), and no word rules that out"""
    name = norm(col)
    if not _RX[kind].search(name):
        return False
    if kind == "id" and _RX["count"].search(name) and not _NOT["count"].search(name):
        return False  # visitsNumber, number_of_orders: a count, not an identifier
    bad = _NOT.get(kind)
    return not (bad and bad.search(name))


def columns(df, kind: str) -> list:
    """the columns of df whose name says `kind`, in table order"""
    return [c for c in df.columns if says(kind, c)]
