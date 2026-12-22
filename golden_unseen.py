# Unseen-data test sets: the held-out score that can be quoted to clients (SCORE_LOG.md).
#
# Why: every dataset in golden_sets.py and golden_train.py was used to fix the agent, so a high score there
# only shows that old fixes still work. Clients bring files the agent has never seen. These sets measure that.
#
# Rules (agreed 2026-12-22):
#   1. Two NEW public datasets each month: one shop sales file and one from another field (month 1: the other
#      one is Arabic). About 10 questions each, plus cleaning cases on the same files.
#   2. Questions, answer keys and cleaning cases are LOCKED before the first run (unseen_lock.json holds their
#      hashes; check with  python eval_unseen.py --check). Only the FIRST full run counts: eval.py writes its line
#      in SCORE_LOG.md. Never run these sets with --learn.
#   3. golden_sets.py merges these sets into DATASETS with "unseen": True; the learning loops skip such sets,
#      so the agent cannot learn from them before their counted run.
#   4. After the counted run, move the set to golden_train.py, where fixing is allowed, and pick 2 new datasets.
#   5. Quote a number to clients only after about 40 counted questions, and always as a range (SCORE_LOG.md).
#
# The questions were written as a manager would type them; the trap is in the data, not in the wording.
# They were not tried on the agent and not chosen by what the agent handles well.
#
# Same question format as golden_sets.py (id, q, ref, pct, kind, note, tol, close).
#
# Run (Anaconda Prompt, inside the agent folder), one set per day on the Groq free tier:
#   python eval_unseen.py --check                  no model calls: lock, answer keys, cleaning cases
#   python eval.py --dataset unseen_bakery         the counted run (11 questions, about 22-44 Groq calls)
#   python eval.py --dataset unseen_saudi_sales    the counted run (12 questions)
#   python eval_cleaning.py --cases unseen_bakery_clean unseen_saudi_clean   cleaning, counted first run

import pandas as pd

# ------------------------------------------------------------------ month 1 (2026-12): French bakery sales
# 234,005 sale lines of a French bakery, 2 Jan 2021 to 30 Sep 2022 (Kaggle "French bakery daily sales",
# here a public GitHub copy pinned to one commit, so the file can never change).
# Real mess:
#   - unit_price is text with a decimal COMMA and a euro sign: "0,90 €" (comma as thousands gives 90, not 0.90)
#   - date is M/D/YYYY text ("1/2/2021" = 2 January), time is "8:38"
#   - returns are lines with a NEGATIVE Quantity (1,295 lines); revenue is net of them
#   - "COUPE" (0,15 €) is the bread-slicing service, not a product; "." is a real article name (5 lines)
#   - 2022 stops at 30 September, so 2021 vs 2022 must compare the same months
#   - a leftover index column ("Unnamed: 0" after reading) with gaps
BAKERY_HELPERS = r'''
import pandas as pd
import numpy as np

def price(df):
    s = df["unit_price"].astype(str).str.replace("€", "", regex=False).str.replace("\u202f", "", regex=False)
    return pd.to_numeric(s.str.replace(",", ".", regex=False).str.strip(), errors="coerce")

def revenue(df):
    """net: returns (negative Quantity) subtract"""
    return df["Quantity"] * price(df)

def day(df):
    return pd.to_datetime(df["date"], format="%m/%d/%Y")
'''

BAKERY = [
    {"id": "bk01", "q": "What was the total revenue in 2021?",
     "ref": 'r = revenue(df)[day(df).dt.year == 2021].sum()\nresult = {"revenue_2021": round(float(r), 2)}',
     "note": "net of returns; leaving the returns out adds under 1% (still close)"},
    {"id": "bk02", "q": "How many tickets (receipts) are there in the data?",
     "ref": 'result = {"tickets": int(df["ticket_number"].nunique())}',
     "note": "unique ticket numbers, not rows (one ticket has several lines)"},
    {"id": "bk03", "q": "What is the average amount a customer spends per ticket?",
     "ref": 'result = {"avg_ticket": round(float(revenue(df).sum() / df["ticket_number"].nunique()), 2)}',
     "note": "total net revenue / unique tickets, whole period"},
    {"id": "bk04", "q": "Which article brings in the most revenue, and how much?",
     "ref": 'r = revenue(df).groupby(df["article"]).sum().sort_values(ascending=False)\n'
            'result = {"revenue": round(float(r.iloc[0]), 2), "_names": [r.index[0]]}'},
    {"id": "bk05", "q": "How many TRADITIONAL BAGUETTE were sold in total?",
     "ref": 'm = df["article"] == "TRADITIONAL BAGUETTE"\nresult = {"units": int(df.loc[m, "Quantity"].sum())}',
     "note": "net units (returns subtract); counting rows instead of Quantity is wrong"},
    {"id": "bk06", "q": "How many sale lines are returns, and what share of all lines is that?",
     "ref": 'n = int((df["Quantity"] < 0).sum())\nresult = {"returns": n, "share_%": round(100 * n / len(df), 2)}',
     "pct": ["share_%"], "note": "a return is a line with a negative Quantity"},
    {"id": "bk07", "q": "Which day of the week has the highest average daily revenue, and what is that average?",
     "ref": 'd = revenue(df).groupby(day(df)).sum()\n'
            'r = d.groupby(d.index.day_name()).mean().sort_values(ascending=False)\n'
            'result = {"avg_daily_revenue": round(float(r.iloc[0]), 2), "_names": [r.index[0]]}',
     "note": "revenue per calendar day, then the mean per weekday (only days with sales)"},
    {"id": "bk08", "q": "At what hour of the day are the most tickets, and how many?",
     "ref": 'h = pd.to_datetime(df["time"], format="%H:%M").dt.hour\n'
            'r = df.assign(h=h).groupby("h")["ticket_number"].nunique().sort_values(ascending=False)\n'
            'result = {"hour": int(r.index[0]), "tickets": int(r.iloc[0])}',
     "note": "unique tickets per hour of the time column; counting lines gives a bigger number (wrong)"},
    {"id": "bk09", "q": "Did revenue grow in 2022 compared with 2021? By how much in percent?",
     "ref": 'd, r = day(df), revenue(df)\nm = d.dt.month <= 9\n'
            'a, b = r[m & (d.dt.year == 2021)].sum(), r[m & (d.dt.year == 2022)].sum()\n'
            'result = {"growth_%": round(float(100 * (b - a) / a), 2)}',
     "pct": ["growth_%"],
     "note": "the data stops on 30 Sep 2022, so the fair answer compares January-September of both years. "
             "Full 2021 vs part of 2022 shows a fall that is not real (wrong)"},
    {"id": "bk10", "q": "Which month had the highest revenue, and how much was it?",
     "ref": 'r = revenue(df).groupby(day(df).dt.to_period("M")).sum().sort_values(ascending=False)\n'
            'result = {"revenue": round(float(r.iloc[0]), 2)}',
     "note": "year and month (2021-07 and 2022-07 are different months); only the amount is checked"},
    {"id": "bk11", "q": "What is the profit margin of each article?",
     "ref": "result = {}", "kind": "refuse", "note": "there are no costs in the data"},
]

# ------------------------------------------------------------------ month 1 (2026-12): Saudi real estate sales (Arabic)
# 59,099 property sale deals registered by the Saudi Ministry of Justice, Q1 2024 (1 Jan - 31 Mar 2024), from the
# public "Saudi Real Estate Open Data" collection (KSA Open Data License), pinned to one commit.
# Arabic column names and values, real mess:
#   - السعر (price) is text with thousands commas: "3,575,000"; المساحة (area) is text, some with commas "5,291.00"
#   - "المدينة / الحي" holds city AND district in one cell: "الرياض/النظيم", "الدمام/ الشعلة " (spaces vary)
#   - two date columns: Gregorian "2024/01/01" and Hijri "1445/06/19" (a Hijri date read as Gregorian is wrong)
#   - Ta-marbuta spellings: city "جده" (not جدة), "بريده", region "منطقة مكة المكرمه" while the city is "مكة المكرمة"
#   - عدد العقارات: some deals cover several properties (up to 100+)
#   - 7,605 rows repeat another row except the reference number: separate deals (unique ids), they stay
SAUDI_HELPERS = r'''
import pandas as pd
import numpy as np

def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")

def district(df):
    return df["المدينة / الحي"].astype(str).str.split("/", n=1).str[1].str.strip()

def gdate(df):
    return pd.to_datetime(df["تاريخ الصفقة ميلادي"], format="%Y/%m/%d")
'''

SAUDI = [
    {"id": "sa01", "q": "ما إجمالي قيمة الصفقات العقارية في الملف بالريال؟",
     "ref": 'result = {"total_sar": float(num(df["السعر"]).sum())}',
     "note": "all rows as published (each row has its own reference number)"},
    {"id": "sa02", "q": "كم عدد الصفقات في كل تصنيف عقاري؟",
     "ref": 'r = df["تصنيف العقار"].value_counts()\nresult = {k: int(v) for k, v in r.items()}'},
    {"id": "sa03", "q": "ما متوسط سعر الصفقة السكنية في مدينة الرياض؟",
     "ref": 'm = (df["المدينة"] == "الرياض") & (df["تصنيف العقار"] == "سكني")\n'
            'result = {"mean_price": round(float(num(df.loc[m, "السعر"]).mean()), 2)}',
     "note": "city column = الرياض (not the whole Riyadh region)"},
    {"id": "sa04", "q": "ما هي المدينة الثانية بعد الرياض في عدد الصفقات، وكم عدد صفقاتها؟",
     "ref": 'r = df["المدينة"].value_counts()\nresult = {"deals": int(r.iloc[1]), "_names": [r.index[1]]}',
     "note": "جده, written with ه in the data"},
    {"id": "sa05", "q": "ما هو أكثر حي في مدينة الرياض من حيث عدد الصفقات، وكم صفقة فيه؟",
     "ref": 'm = df["المدينة"] == "الرياض"\nr = district(df[m]).value_counts()\n'
            'result = {"deals": int(r.iloc[0]), "_names": [r.index[0]]}',
     "note": "the district is the part after '/' in 'المدينة / الحي', spaces trimmed"},
    {"id": "sa06", "q": "ما هو الوسيط لسعر المتر المربع في الصفقات السكنية بمدينة الرياض؟",
     "ref": 'm = (df["المدينة"] == "الرياض") & (df["تصنيف العقار"] == "سكني")\n'
            'ppm = num(df.loc[m, "السعر"]) / num(df.loc[m, "المساحة"])\n'
            'result = {"median_sar_per_m2": round(float(ppm.median()), 2)}',
     "note": "price / area for each deal, then the median. Reading area '5,291.00' as missing changes it a little"},
    {"id": "sa07", "q": "كم عدد الصفقات التي تشمل أكثر من عقار واحد؟",
     "ref": 'result = {"multi": int((df["عدد العقارات"] > 1).sum())}'},
    {"id": "sa08", "q": "كم عدد الصفقات التي تمت في شهر رمضان؟",
     "ref": 'h = df["تاريخ الصفقة هجري"].astype(str).str.split("/").str[1].astype(int)\n'
            'result = {"ramadan_deals": int((h == 9).sum())}',
     "note": "Hijri month 9 of 1445 (11-31 March 2024 in this file). Gregorian March as a whole is wrong"},
    {"id": "sa09", "q": "Which region has the highest average deal price, and what is it?",
     "ref": 'r = num(df["السعر"]).groupby(df["المنطقة"]).mean().sort_values(ascending=False)\n'
            'result = {"mean_price": round(float(r.iloc[0]), 2), "_names": [r.index[0]]}'},
    {"id": "sa10", "q": "ما متوسط مساحة الأراضي في الصفقات الزراعية بالمتر المربع؟",
     "ref": 'm = df["تصنيف العقار"] == "زراعي"\nresult = {"mean_area_m2": round(float(num(df.loc[m, "المساحة"]).mean()), 2)}',
     "note": "area is text and some values have thousands commas; dropping those rows is wrong"},
    {"id": "sa11", "q": "By how much did the total deal value change from January to March 2024, in percent?",
     "ref": 'v = num(df["السعر"]).groupby(gdate(df).dt.month).sum()\n'
            'result = {"change_%": round(float(100 * (v[3] - v[1]) / v[1]), 2)}', "pct": ["change_%"]},
    {"id": "sa12", "q": "ما متوسط عمر المشترين؟",
     "ref": "result = {}", "kind": "refuse", "note": "there is no buyer information in the data"},
]

# ------------------------------------------------------------------ files (raw GitHub URLs pinned to one commit: the bytes never change)
# "unseen": True tells eval.py to log the first full run in SCORE_LOG.md and tells the learning loops to skip the set.
# Cleaning cases on the same files: cleaning_cases_unseen.py
UNSEEN = {
    "unseen_bakery": {
        "month": "2026-12", "field": "shop sales (French bakery)",
        "unseen": True,
        "file": "https://raw.githubusercontent.com/Shimanga/Exploratory-Sales-Data-Analysis/"
               "60f3bece7d424f1c2ed8a8ea993fb1c15ac44736/Bakery%20sales%20raw.csv",
        "source": "Kaggle 'French bakery daily sales' (public GitHub copy)",
        "helpers": BAKERY_HELPERS, "questions": BAKERY},
    "unseen_saudi_sales": {
        "month": "2026-12", "field": "real estate (Saudi MOJ deals, Arabic)",
        "unseen": True,
        "file": "https://raw.githubusercontent.com/civillizard/Saudi-Real-Estate-Data/"
               "2f64845de541659ef58d64c062c4a761e2e00640/moj/sales/MOJ-Sales-2024-Q1.csv",
        "source": "Saudi Ministry of Justice open data via github.com/civillizard/Saudi-Real-Estate-Data "
                  "(KSA Open Data License)",
        "helpers": SAUDI_HELPERS, "questions": SAUDI},
}
