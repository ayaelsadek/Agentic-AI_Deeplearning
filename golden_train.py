# Train pool for eval.py --learn: harder but realistic questions the agent may still get wrong.
#
# Why a separate pool: lessons (dev_lessons.py) are written only when an answer FAILS. The 5 golden sets in
# golden_sets.py score 15/15, so --learn on them teaches nothing. This pool is where --learn runs.
#
#   train_internshala, train_telco, train_hotels, train_netflix, train_hard
#       new, harder questions on the same 5 files (same answer-key helpers as golden_sets.py)
#   chipotle   4,622 order LINES of 1,834 orders; item_price is text ("$16.98 ") and is the LINE total
#              (quantity already included); drinks have two names (Canned Soda / Canned Soft Drink)
#   horror     3,328 horror movies; budget in 20+ currencies ("$1,000,000", "£500,000", "AUD 30,000");
#              release_date is "26-Oct-12" or only "2017"; "NOT RATED" and "UNRATED"; 16 exact duplicate rows
#   chocolate  2,530 chocolate bar reviews; cocoa_percent is text ("76%"); ingredients are codes
#              ("3- B,S,C" = 3 ingredients: beans, sugar, cocoa butter; S* = sweetener other than sugar)
#
# Questions were checked against the rule "would a manager actually type this?": short business questions
# with one right answer, the trap is in the DATA, not in the wording.
#
# Rules for the pool (see the plan, "Train: the lessons loop"):
#   - run with --learn; never use these sets to judge a release
#   - a question that passes 3 runs in a row has nothing left to teach: move it to golden_sets.py (regression)
#   - check every answer key for free:  python eval.py --selftest
from golden_sets import HARD_HELPERS, HOTELS_HELPERS, INTERNSHALA_HELPERS, NETFLIX_HELPERS, TELCO_HELPERS

# ------------------------------------------------------------------ Internshala (harder)
T_INTERNSHALA_HELPERS = INTERNSHALA_HELPERS + r'''
def weekly_stipend(s):
    """answer-key rule: only '₹ ... /week' values; a range is its midpoint"""
    s = s.astype(str)
    keep = s.str.contains("₹") & s.str.contains("/week")
    nums = s.str.replace(",", "", regex=False).str.findall(r"\d+(?:\.\d+)?")
    val = nums.apply(lambda L: float(np.mean([float(x) for x in L])) if L else np.nan)
    return val.where(keep)

def duration_months(s):
    """'3 Months' = 3, '1 Week' = 1 / 4.345 months"""
    s = s.astype(str).str.strip()
    n = s.str.extract(r"(\d+)")[0].astype(float)
    return n.where(~s.str.contains("Week"), n / 4.345)
'''

T_INTERNSHALA = [
    {"id": "ti01", "q": "Remove the duplicate postings. How many internships are left, and what share of them are Work from home?",
     "ref": 'd = df.drop_duplicates()\nn = int((d["Location"].str.strip() == "Work from home").sum())\n'
            'result = {"rows": len(d), "wfh_share_%": round(100 * n / len(d), 2)}',
     "pct": ["wfh_share_%"], "note": "exact duplicate rows removed first (16)"},
    {"id": "ti02", "q": "What is the median monthly stipend in each of the 3 cities with the most internships? Show how many internships each median is based on.",
     "ref": 'v = monthly_stipend(df["Stipend"])\nloc = single_city(df["Location"])\n'
            'top = loc[loc != "Work from home"].value_counts().head(3).index\nresult = {}\n'
            'for c in top:\n    x = v[loc == c].dropna()\n    result[c + "_median"] = float(x.median())\n    result[c + "_n"] = int(len(x))\n'
            'result["_names"] = list(top)',
     "close": 0.1, "note": "single-city rows only (as in in09); n = rows with a ₹ /month stipend"},
    {"id": "ti03", "q": "Some internships pay per week. What is the median weekly stipend, and how many internships pay weekly?",
     "ref": 'v = weekly_stipend(df["Stipend"]).dropna()\nresult = {"median_weekly": float(v.median()), "n": int(len(v))}',
     "note": "trap: /week rows must not be mixed with /month rows"},
    {"id": "ti04", "q": "What is the average internship length in months? Some durations are given in weeks.",
     "ref": 'result = {"mean_months": round(float(duration_months(df["Duration"]).mean()), 2)}',
     "note": "weeks / 4.345; reading only the digits counts '2 Weeks' as 2 months"},
    {"id": "ti05", "q": "Which skill is asked for most often in Work from home internships, and in what share of those internships?",
     "ref": 'w = df[df["Location"].str.strip() == "Work from home"]\n'
            'sk = w["Skills"].dropna().str.split(",").apply(lambda L: sorted({x.strip() for x in L if x.strip()})).explode()\n'
            'top = sk.value_counts().head(1)\n'
            'result = {"count": int(top.iloc[0]), "share_%": round(100 * top.iloc[0] / len(w), 2), "_names": [top.index[0]]}',
     "pct": ["share_%"], "close": 0.06, "note": "share of all WFH internships; dividing by WFH rows with skills gives a bit more"},
    {"id": "ti06", "q": "Which 3 job titles pay the highest median monthly stipend? Only count titles with at least 30 internships.",
     "ref": 'v = monthly_stipend(df["Stipend"])\nt = df["Title"].str.strip()\n'
            'g = v.groupby(t).agg(["median", "count"])\ng = g[g["count"] >= 30].sort_values(["median", "count"], ascending=False).head(3)\n'
            'result = {k + "_median": float(m) for k, m in g["median"].items()}\nresult["_names"] = list(g.index)',
     "note": "at least 30 internships WITH a monthly stipend; ties on the median are sorted by count"},
]

# ------------------------------------------------------------------ Telco (harder)
T_TELCO_HELPERS = TELCO_HELPERS + r'''
EXTRAS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
'''

T_TELCO = [
    {"id": "tt01", "q": "How does churn compare for customers in their first year (12 months or less) versus customers who have been with us longer?",
     "ref": 'c = churned(df)\nnew = df["tenure"] <= 12\n'
            'result = {"first_year_%": round(100 * c[new].mean(), 2), "longer_%": round(100 * c[~new].mean(), 2), "first_year_n": int(new.sum())}',
     "pct": ["first_year_%", "longer_%"]},
    {"id": "tt02", "q": "Do customers who pay by electronic check churn more than customers on automatic payments (bank transfer or credit card)?",
     "ref": 'c = churned(df)\npm = df["PaymentMethod"]\nauto = pm.str.contains("automatic")\n'
            'result = {"electronic_check_%": round(100 * c[pm == "Electronic check"].mean(), 2), "automatic_%": round(100 * c[auto].mean(), 2)}',
     "pct": ["electronic_check_%", "automatic_%"], "note": "automatic = 'Bank transfer (automatic)' + 'Credit card (automatic)' together"},
    {"id": "tt03", "q": "How much monthly revenue are we losing from customers who churned, and what share of total monthly revenue is that?",
     "ref": 'c = churned(df) == 1\nlost = df.loc[c, "MonthlyCharges"].sum()\n'
            'result = {"lost_monthly": round(float(lost), 2), "share_%": round(100 * lost / df["MonthlyCharges"].sum(), 2)}',
     "pct": ["share_%"]},
    {"id": "tt04", "q": "Which mix of contract type and internet service churns the most? Only count groups with at least 100 customers.",
     "ref": 'g = churned(df).groupby([df["Contract"], df["InternetService"]]).agg(["mean", "size"])\n'
            'g = g[g["size"] >= 100].sort_values("mean", ascending=False)\n'
            'result = {"rate_%": round(100 * float(g["mean"].iloc[0]), 2), "n": int(g["size"].iloc[0]), "_names": list(g.index[0])}',
     "pct": ["rate_%"], "note": "a two-way group; the small groups (under 100) are left out"},
    {"id": "tt05", "q": "Do internet customers with tech support churn less than those without it?",
     "ref": 'r = churned(df).groupby(df["TechSupport"]).mean() * 100\n'
            'result = {"with_support_%": round(float(r["Yes"]), 2), "without_support_%": round(float(r["No"]), 2)}',
     "pct": ["with_support_%", "without_support_%"],
     "note": "trap: 'No internet service' is not 'No'; it must be left out"},
    {"id": "tt06", "q": "On average, how many extra services does a customer have (online security, online backup, device protection, tech support, streaming TV, streaming movies)?",
     "ref": 'result = {"mean_extras": round(float((df[EXTRAS] == "Yes").sum(axis=1).mean()), 2)}',
     "note": "'No internet service' counts as 0"},
]

# ------------------------------------------------------------------ Hotels (harder)
T_HOTELS_HELPERS = HOTELS_HELPERS + r'''
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
'''

T_HOTELS = [
    {"id": "th01", "q": "Did bookings grow from 2016 to 2017? The 2017 data stops in August, so compare January to August of both years.",
     "ref": 'jan_aug = df["arrival_date_month"].isin(MONTHS[:8])\ny = df[jan_aug]["arrival_date_year"].value_counts()\n'
            'result = {"jan_aug_2016": int(y[2016]), "jan_aug_2017": int(y[2017]), "growth_%": round(100 * (y[2017] / y[2016] - 1), 2)}',
     "pct": ["growth_%"], "note": "a partial year must not be compared with a full one"},
    {"id": "th02", "q": "In which month is the Resort Hotel's average daily rate highest, and what is it?",
     "ref": 'r = df[df["hotel"] == "Resort Hotel"].groupby("arrival_date_month")["adr"].mean().sort_values(ascending=False)\n'
            'result = {"mean_adr": round(float(r.iloc[0]), 2), "_names": [r.index[0]]}',
     "note": "all years together, all bookings"},
    {"id": "th03", "q": "Are bookings from Portugal cancelled more often than bookings from other countries?",
     "ref": 'pt = df["country"] == "PRT"\n'
            'result = {"portugal_%": round(100 * df.loc[pt, "is_canceled"].mean(), 2), "other_%": round(100 * df.loc[~pt, "is_canceled"].mean(), 2)}',
     "pct": ["portugal_%", "other_%"], "close": 0.06,
     "note": "country is an ISO code (PRT); 488 rows have no country and count as 'other' (leaving them out is close)"},
    {"id": "th04", "q": "Leaving out cancelled bookings, what is the average revenue per stay (daily rate times nights) for each hotel?",
     "ref": 'k = df[df["is_canceled"] == 0]\nrev = k["adr"] * (k["stays_in_weekend_nights"] + k["stays_in_week_nights"])\n'
            'r = rev.groupby(k["hotel"]).mean()\n'
            'result = {"City Hotel": round(float(r["City Hotel"]), 2), "Resort Hotel": round(float(r["Resort Hotel"]), 2)}'},
    {"id": "th05", "q": "Which market segment has the highest cancellation rate? Only count segments with at least 1,000 bookings.",
     "ref": 'g = df.groupby("market_segment")["is_canceled"].agg(["mean", "size"])\n'
            'g = g[g["size"] >= 1000].sort_values("mean", ascending=False)\n'
            'result = {"rate_%": round(100 * float(g["mean"].iloc[0]), 2), "n": int(g["size"].iloc[0]), "_names": [g.index[0]]}',
     "pct": ["rate_%"]},
    {"id": "th06", "q": "How many bookings have no guests at all (no adults, no children and no babies)?",
     "ref": 'none = (df["adults"] == 0) & (df["children"].fillna(0) == 0) & (df["babies"] == 0)\nresult = {"no_guests": int(none.sum())}',
     "note": "children has 4 missing values, counted as 0"},
]

# ------------------------------------------------------------------ Netflix (harder)
T_NETFLIX = [
    {"id": "tn01", "q": "How many titles were added to Netflix each year from 2016 to 2020?",
     "ref": 'y = added_dates(df).dt.year.value_counts()\nresult = {f"added_{k}": int(y[k]) for k in range(2016, 2021)}',
     "note": "date_added has leading spaces on some rows"},
    {"id": "tn02", "q": "What share of the titles added in 2020 were TV shows?",
     "ref": 'a = df[added_dates(df).dt.year == 2020]\nresult = {"tv_share_%": round(100 * (a["type"] == "TV Show").mean(), 2), "added_2020": len(a)}',
     "pct": ["tv_share_%"]},
    {"id": "tn03", "q": "Which 3 countries made the most movies released in 2010 or later? A movie can list several countries.",
     "ref": 'm = df[(df["type"] == "Movie") & (df["release_year"] >= 2010)]\ntop = split_list(m["country"]).value_counts().head(3)\n'
            'result = {k: int(v) for k, v in top.items()}\nresult["_names"] = list(top.index)',
     "ordered": True},
    {"id": "tn04", "q": "How long does a movie usually wait between its release and being added to Netflix? Give the median in years.",
     "ref": 'm = df["type"] == "Movie"\ngap = (added_dates(df).dt.year - df["release_year"])[m].dropna()\n'
            'result = {"median_gap_years": float(gap.median())}',
     "close": 0.5, "note": "year added minus release year; with exact dates the median is about the same"},
    {"id": "tn05", "q": "What are the 3 most common genres for titles from India?",
     "ref": 'ind = df["country"].fillna("").str.split(",").apply(lambda L: "India" in [x.strip() for x in L])\n'
            'top = split_list(df.loc[ind, "listed_in"]).value_counts().head(3)\n'
            'result = {k: int(v) for k, v in top.items()}\nresult["_names"] = list(top.index)',
     "ordered": True, "note": "a title from India and another country counts"},
    {"id": "tn06", "q": "What share of the catalogue is for kids (rated TV-Y, TV-Y7, TV-Y7-FV, TV-G or G)?",
     "ref": 'kids = df["rating"].isin(["TV-Y", "TV-Y7", "TV-Y7-FV", "TV-G", "G"])\n'
            'result = {"kids_%": round(100 * kids.mean(), 2), "kids_titles": int(kids.sum())}',
     "pct": ["kids_%"]},
]

# ------------------------------------------------------------------ HARD, Arabic (harder)
T_HARD = [
    {"id": "ta01", "q": "ما نسبة التقييمات السلبية (1 أو 2) لكل نوع مسافر: أسرة، زوج، مسافر منفرد؟",
     "ref": 'u = df["user type"].str.strip()\nlow = df["rating"] <= 2\nr = (low.groupby(u).mean() * 100).round(2)\n'
            'result = {t: float(r[t]) for t in TRAVELLER_TYPES}',
     "pct": ["أسرة", "زوج", "مسافر منفرد"]},
    {"id": "ta02", "q": "ما هي أعلى 3 فنادق تقييماً من بين الفنادق التي لديها 500 مراجعة على الأقل؟",
     "ref": 'g = df.groupby(df["Hotel name"].str.strip())["rating"].agg(["mean", "size"])\n'
            'g = g[g["size"] >= 500].sort_values("mean", ascending=False).head(3)\n'
            'result = {f"mean_{i+1}": round(float(m), 2) for i, m in enumerate(g["mean"])}\nresult["_names"] = list(g.index)',
     "ordered": True, "note": "names as written in the data"},
    {"id": "ta03", "q": "ما متوسط عدد الليالي لكل نوع مسافر؟",
     "ref": 'n = nights_number(df["nights"])\nu = df["user type"].str.strip()\nr = n.groupby(u).mean().round(2)\n'
            'result = {t: float(r[t]) for t in TRAVELLER_TYPES}',
     "note": "trap: 'ليلة واحدة' = 1 and 'ليلتين' = 2 have no digits"},
    {"id": "ta04", "q": "What share of family (أسرة) reviews are for stays of 3 nights or more?",
     "ref": 'f = df["user type"].str.strip() == "أسرة"\nn = nights_number(df["nights"])[f]\n'
            'result = {"share_%": round(100 * (n >= 3).sum() / n.notna().sum(), 2)}',
     "pct": ["share_%"], "close": 0.06, "note": "of family reviews with a known number of nights"},
    {"id": "ta05", "q": "كم مراجعة مكررة (نفس الفندق ونفس نص المراجعة)؟",
     "ref": 'result = {"duplicates": int(df.duplicated(["Hotel name", "review"]).sum())}',
     "note": "the second and later copies are counted, not the first"},
]

# ------------------------------------------------------------------ NEW: Chipotle orders (messy)
CHIPOTLE_HELPERS = r'''
import pandas as pd
import numpy as np

def price(df):
    """'$16.98 ' -> 16.98; this is the LINE total (quantity already included)"""
    return pd.to_numeric(df["item_price"].astype(str).str.replace("$", "", regex=False).str.strip(), errors="coerce")

def is_soda(df):
    return df["item_name"].isin(["Canned Soda", "Canned Soft Drink"])
'''

CHIPOTLE = [
    {"id": "cp01", "q": "How many orders are there, what is the total revenue, and what is the average order value?",
     "ref": 'p = price(df)\norders = df["order_id"].nunique()\n'
            'result = {"orders": int(orders), "revenue": round(float(p.sum()), 2), "avg_order": round(float(p.sum() / orders), 2)}',
     "note": "traps: 4,622 rows are order LINES, not orders; item_price already includes quantity"},
    {"id": "cp02", "q": "Which 5 items bring in the most revenue?",
     "ref": 'r = price(df).groupby(df["item_name"]).sum().sort_values(ascending=False).head(5)\n'
            'result = {k: round(float(v), 2) for k, v in r.items()}\nresult["_names"] = list(r.index)',
     "ordered": True, "note": "price x quantity double-counts the 224 lines with quantity > 1"},
    {"id": "cp03", "q": "How many items does a typical order have? Give the median and the average, counting quantity.",
     "ref": 'q = df.groupby("order_id")["quantity"].sum()\nresult = {"median_items": float(q.median()), "mean_items": round(float(q.mean()), 2)}'},
    {"id": "cp04", "q": "What is the usual price of one Chicken Bowl?",
     "ref": 'c = df[df["item_name"] == "Chicken Bowl"]\nunit = (price(c) / c["quantity"]).round(2)\n'
            'result = {"most_common_unit_price": float(unit.mode().iloc[0])}',
     "note": "line price / quantity, most common value; the line price alone mixes in the 2-bowl lines"},
    {"id": "cp05", "q": "What share of Chicken Bowls come with guacamole?",
     "ref": 'c = df[df["item_name"] == "Chicken Bowl"]\ng = c["choice_description"].fillna("").str.contains("Guacamole")\n'
            'result = {"guac_%": round(100 * c.loc[g, "quantity"].sum() / c["quantity"].sum(), 2)}',
     "pct": ["guac_%"], "close": 0.06, "note": "by bowls (quantity); by order lines gives almost the same"},
    {"id": "cp06", "q": "Counting single cans only (not 6-packs), which soft drink flavour sells the most cans? Coke and Coca Cola are the same drink.",
     "ref": 's = df[is_soda(df)]\nf = s["choice_description"].str.strip("[]").replace({"Coca Cola": "Coke"})\n'
            'top = s["quantity"].groupby(f).sum().sort_values(ascending=False).head(1)\n'
            'result = {"cans": int(top.iloc[0]), "_names": [top.index[0]]}',
     "note": "cans = sum of quantity over single-can lines ('Canned Soda' + 'Canned Soft Drink'); the flavour is in "
             "choice_description. Coke 122 + Coca Cola 32 = 154 cans beats Diet Coke 134. "
             "Traps: two names for the can, two spellings of Coke, 6 Pack Soft Drink left out, lines vs cans"},
    {"id": "cp07", "q": "What share of orders include chips of any kind?",
     "ref": 'has = df["item_name"].str.contains("Chips").groupby(df["order_id"]).any()\nresult = {"orders_with_chips_%": round(100 * has.mean(), 2)}',
     "pct": ["orders_with_chips_%"], "note": "of orders, not of order lines"},
    {"id": "cp08", "q": "Forecast next month's revenue.",
     "ref": "result = {}", "kind": "refuse", "note": "there are no dates in the data"},
]

# ------------------------------------------------------------------ NEW: horror movies (messy)
HORROR_HELPERS = r'''
import re
import pandas as pd
import numpy as np

def budget_usd(df):
    """only budgets written in US dollars ('$1,000,000'); other currencies are NaN"""
    b = df["budget"].astype(str).str.strip()
    usd = b.str.startswith("$")
    return pd.to_numeric(b.str.replace(r"[^\d]", "", regex=True), errors="coerce").where(usd)

def release_year(df):
    """'26-Oct-12' -> 2012, '2017' -> 2017"""
    d = df["release_date"].astype(str).str.strip()
    four = d.str.fullmatch(r"\d{4}")
    y = pd.to_datetime(d.where(~four), format="%d-%b-%y", errors="coerce").dt.year
    return y.where(~four, pd.to_numeric(d.where(four), errors="coerce"))

def run_minutes(df):
    return pd.to_numeric(df["movie_run_time"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
'''

HORROR = [
    {"id": "hm01", "q": "How many movies are left after removing duplicate rows?",
     "ref": 'result = {"movies": len(df.drop_duplicates())}', "tol": 0.001, "close": 0.001,
     "note": "16 exact duplicate rows"},
    {"id": "hm02", "q": "What is the median budget of the movies, and how many movies is it based on?",
     "ref": 'b = budget_usd(df).dropna()\nresult = {"median_usd": float(b.median()), "n": int(len(b))}',
     "note": "trap: budgets are in 20+ currencies; only US dollar budgets can be compared (913 rows). "
             "Mixing currencies as plain numbers is wrong"},
    {"id": "hm03", "q": "How many movies have a budget in a currency other than US dollars?",
     "ref": 'b = df["budget"].dropna().astype(str).str.strip()\nresult = {"non_usd": int((~b.str.startswith("$")).sum())}'},
    {"id": "hm04", "q": "Which release year has the most movies, and how many?",
     "ref": 'y = release_year(df).value_counts().head(1)\nresult = {"year": int(y.index[0]), "movies": int(y.iloc[0])}',
     "close": 0.06, "note": "release_date is '26-Oct-12' or only '2017'; both formats must be read"},
    {"id": "hm05", "q": "What is the average review rating in the 3 countries with the most movies?",
     "ref": 'top = df["release_country"].value_counts().head(3).index\nr = df.groupby("release_country")["review_rating"].mean()\n'
            'result = {c: round(float(r[c]), 2) for c in top}\nresult["_names"] = list(top)'},
    {"id": "hm06", "q": "What is the median run time in minutes, and how many movies have a run time?",
     "ref": 'm = run_minutes(df).dropna()\nresult = {"median_min": float(m.median()), "n": int(len(m))}'},
    {"id": "hm07", "q": "What share of movies have no official rating?",
     "ref": 'r = df["movie_rating"].astype(str).str.strip()\nnone = df["movie_rating"].isna() | r.isin(["NOT RATED", "UNRATED"])\n'
            'result = {"no_rating_%": round(100 * none.mean(), 2)}',
     "pct": ["no_rating_%"], "close": 0.08,
     "note": "missing + 'NOT RATED' + 'UNRATED' (two spellings of the same thing)"},
    {"id": "hm08", "q": "Which genre is most often combined with horror?",
     "ref": 'g = df["genres"].dropna().str.split("|").explode().str.strip()\ntop = g[g != "Horror"].value_counts().head(1)\n'
            'result = {"movies": int(top.iloc[0]), "_names": [top.index[0]]}',
     "note": "genres are separated by '|' with spaces"},
]

# ------------------------------------------------------------------ NEW: chocolate bar ratings (messy)
CHOCOLATE_HELPERS = r'''
import pandas as pd
import numpy as np

def cocoa(df):
    return pd.to_numeric(df["cocoa_percent"].astype(str).str.replace("%", "", regex=False).str.strip(), errors="coerce")

def ingredient_codes(df):
    """'3- B,S,C' -> ['B', 'S', 'C']; missing stays NaN"""
    s = df["ingredients"].dropna().astype(str).str.split("-", n=1).str[1]
    return s.str.split(",").apply(lambda L: [x.strip() for x in L])
'''

CHOCOLATE = [
    {"id": "ch01", "q": "What is the average cocoa percentage of the bars?",
     "ref": 'result = {"mean_cocoa_%": round(float(cocoa(df).mean()), 2)}', "note": "text '76%' must become 76"},
    {"id": "ch02", "q": "Do bars with 70% cocoa or less get better ratings than bars with more than 70%?",
     "ref": 'c = cocoa(df)\nresult = {"up_to_70": round(float(df.loc[c <= 70, "rating"].mean()), 3), "over_70": round(float(df.loc[c > 70, "rating"].mean()), 3)}'},
    {"id": "ch03", "q": "Which 3 bean origins get the highest average rating? Only count origins with at least 50 bars.",
     "ref": 'g = df.groupby("country_of_bean_origin")["rating"].agg(["mean", "size"])\n'
            'g = g[g["size"] >= 50].sort_values("mean", ascending=False).head(3)\n'
            'result = {k: round(float(v), 3) for k, v in g["mean"].items()}\nresult["_names"] = list(g.index)',
     "ordered": True},
    {"id": "ch04", "q": "What share of bars contain lecithin?",
     "ref": 'codes = ingredient_codes(df)\nresult = {"lecithin_%": round(100 * codes.apply(lambda L: "L" in L).mean(), 2)}',
     "pct": ["lecithin_%"], "close": 0.06,
     "note": "L in the ingredient codes; of bars with known ingredients (87 are missing)"},
    {"id": "ch05", "q": "Have ratings gone up over the years? Give the average rating in 2006 and in 2021.",
     "ref": 'r = df.groupby("review_date")["rating"].mean()\nresult = {"avg_2006": round(float(r[2006]), 3), "avg_2021": round(float(r[2021]), 3)}'},
    {"id": "ch06", "q": "What share of the bars are made by American companies?",
     "ref": 'result = {"usa_%": round(100 * (df["company_location"].str.strip() == "U.S.A.").mean(), 2)}',
     "pct": ["usa_%"], "note": "written 'U.S.A.' in the data"},
    {"id": "ch07", "q": "Do bars made with a sugar substitute rate differently from bars made with sugar?",
     "ref": 'codes = ingredient_codes(df)\nr = df.loc[codes.index, "rating"]\n'
            'sub = codes.apply(lambda L: "S*" in L)\nsug = codes.apply(lambda L: "S" in L)\n'
            'result = {"substitute": round(float(r[sub].mean()), 3), "sugar": round(float(r[sug].mean()), 3), "substitute_n": int(sub.sum())}',
     "note": "S* = sweetener other than white sugar; the small group (n) should be said"},
    {"id": "ch08", "q": "What is the average price of a chocolate bar?",
     "ref": "result = {}", "kind": "refuse", "note": "there is no price column"},
]

TRAIN = {
    "train_internshala": {"file": "data/internshala_dataset.csv", "helpers": T_INTERNSHALA_HELPERS, "questions": T_INTERNSHALA},
    "train_netflix": {"file": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2021/2021-04-20/netflix_titles.csv",
                      "helpers": NETFLIX_HELPERS, "questions": T_NETFLIX},
    "train_hotels": {"file": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv",
                     "helpers": T_HOTELS_HELPERS, "questions": T_HOTELS},
    "train_telco": {"file": "data/Telco-Customer-Churn.csv", "helpers": T_TELCO_HELPERS, "questions": T_TELCO},
    "train_hard": {"file": "data/hard_hotel_reviews.csv", "helpers": HARD_HELPERS, "questions": T_HARD,
                   "download": "https://raw.githubusercontent.com/elnagara/HARD-Arabic-Dataset/master/data/balanced-reviews.zip",
                   "download_format": {"sep": "\t", "encoding": "utf-16"}},
    "chipotle": {"file": "data/chipotle_orders.csv", "helpers": CHIPOTLE_HELPERS, "questions": CHIPOTLE},
    "horror": {"file": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2019/2019-10-22/horror_movies.csv",
               "helpers": HORROR_HELPERS, "questions": HORROR},
    "chocolate": {"file": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2022/2022-01-18/chocolate.csv",
                  "helpers": CHOCOLATE_HELPERS, "questions": CHOCOLATE},
}
