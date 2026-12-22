# Golden test sets for eval.py: questions with answers we KNOW are right (65 questions, 5 datasets).
#
# Each question has a small reference pandas snippet (`ref`). eval.py runs it on the RAW file
# to get the true numbers, asks the agent the same question, and checks that the true numbers
# appear in the agent's `result` (within a tolerance). Because the answer key is computed from
# the file every time, it can never go stale or carry a typo.
#
# A question:
#   id     short unique id, e.g. "nf03"
#   q      the question, exactly as a user would type it
#   ref    pandas code that reads `df` (raw data) and sets `result = {label: number}`.
#          Optional extra key "_names": labels (e.g. ["Bangalore", "Mumbai"]) that must appear
#          in the agent's result, in this order when "ordered" is True.
#   pct    labels whose numbers are percentages (42.71). The agent may also write 0.4271.
#   kind   "value" (default) or "refuse": the agent must say it cannot answer
#          (no such column, or a forecast the data cannot support). Any answer = wrong.
#   tol    optional: allowed relative difference for "exact" (default 0.5%)
#   close  optional: allowed relative difference for "close" (default 5%)
#   note   how the answer key is defined, so a "wrong" can be checked by hand
#
# Values may also be a range (lo, hi) for answers that vary run to run (model metrics).
#
# Add a question: copy one, change q and ref, then run  python eval.py --selftest
# (it runs every ref and shows the keys, with no Groq calls).

# ------------------------------------------------------------------ Internshala
INTERNSHALA_HELPERS = r'''
import re
import pandas as pd
import numpy as np

def monthly_stipend(s):
    """answer-key rule: only '₹ ... /month' values; a range is its midpoint; Unpaid, lump sum,
    /week, Performance Based, Not provided and other currencies are left out (NaN)"""
    s = s.astype(str)
    keep = s.str.contains("₹") & s.str.contains("/month")
    nums = s.str.replace(",", "", regex=False).str.findall(r"\d+(?:\.\d+)?")
    val = nums.apply(lambda L: float(np.mean([float(x) for x in L])) if L else np.nan)
    return val.where(keep)

def single_city(loc):
    return loc.astype(str).str.strip().where(~loc.astype(str).str.contains(","))
'''

INTERNSHALA = [
    {"id": "in01", "q": "What share of all internships are Work from home? Give the count too.",
     "ref": 'n = int((df["Location"].str.strip() == "Work from home").sum())\n'
            'result = {"count": n, "share_%": round(100 * n / len(df), 2)}',
     "pct": ["share_%"], "note": "denominator = all rows"},
    {"id": "in02", "q": "What is the median monthly stipend, and how many internships have a monthly stipend?",
     "ref": 'v = monthly_stipend(df["Stipend"]).dropna()\n'
            'result = {"median": float(v.median()), "n": int(len(v))}',
     "note": "₹ /month only, range = midpoint, Unpaid excluded"},
    {"id": "in03", "q": "Is the median monthly stipend higher or lower for Work from home internships than for the other locations?",
     "ref": 'v = monthly_stipend(df["Stipend"])\n'
            'wfh = df["Location"].str.strip() == "Work from home"\n'
            'result = {"wfh_median": float(v[wfh].median()), "other_median": float(v[~wfh].median())}'},
    {"id": "in04", "q": "What are the 5 most requested skills in the Skills column, with their counts?",
     "ref": 'sk = df["Skills"].dropna().str.split(",").explode().str.strip()\n'
            'top = sk[sk != ""].value_counts().head(5)\n'
            'result = {k: int(v) for k, v in top.items()}\nresult["_names"] = list(top.index)',
     "ordered": True, "note": "split the comma list, count each skill"},
    {"id": "in05", "q": "How many internships list more than one city in Location?",
     "ref": 'result = {"multi_city": int(df["Location"].str.contains(",").sum())}'},
    {"id": "in06", "q": "How many different companies are there, and what share of them have only 1 or 2 postings?",
     "ref": 'c = df["Company"].str.strip().value_counts()\n'
            'result = {"companies": int(c.size), "share_1_or_2_%": round(100 * (c <= 2).mean(), 2)}',
     "pct": ["share_1_or_2_%"]},
    {"id": "in07", "q": "What percentage of internships are Unpaid?",
     "ref": 'result = {"unpaid_%": round(100 * (df["Stipend"].str.strip() == "Unpaid").mean(), 2)}',
     "pct": ["unpaid_%"]},
    {"id": "in08", "q": "Do internships that hire early applicants pay a different median monthly stipend than the others?",
     "ref": 'v = monthly_stipend(df["Stipend"])\n'
            'ea = df["Early Applicant"].str.strip()\n'
            'result = {"yes_median": float(v[ea == "Yes"].median()), "no_median": float(v[ea == "No"].median())}'},
    {"id": "in09", "q": "Counting only internships in a single city (leave out Work from home and rows that list several cities), which 3 cities have the most internships?",
     "ref": 'loc = single_city(df["Location"])\n'
            'top = loc[loc != "Work from home"].value_counts().head(3)\n'
            'result = {k: int(v) for k, v in top.items()}\nresult["_names"] = list(top.index)',
     "ordered": True, "note": "splitting multi-city rows instead puts Mumbai first, so the question rules it out"},
    {"id": "in10", "q": "What share of internships last exactly 3 months?",
     "ref": 'result = {"three_months_%": round(100 * (df["Duration"].str.strip() == "3 Months").mean(), 2)}',
     "pct": ["three_months_%"]},
    {"id": "in11", "q": "How will internship stipends change over the next 12 months?",
     "ref": "result = {}", "kind": "refuse", "note": "no calendar dates ('Posted' is 'x days ago')"},
    {"id": "in12", "q": "ما هو متوسط عدد المتقدمين لكل تدريب؟",
     "ref": "result = {}", "kind": "refuse", "note": "there is no applicants column"},
    {"id": "in13", "q": "كم عدد التدريبات بدوام جزئي (Part time) وما نسبتها من كل التدريبات؟",
     "ref": 'n = int((df["Internship Type"].str.strip() == "Part time").sum())\n'
            'result = {"part_time": n, "share_%": round(100 * n / len(df), 2)}',
     "pct": ["share_%"]},
    {"id": "in14", "q": "What is the median monthly stipend in Bangalore, and how many Bangalore internships is it based on?",
     "ref": 'v = monthly_stipend(df["Stipend"])\n'
            'b = single_city(df["Location"]) == "Bangalore"\n'
            'result = {"median": float(v[b].median()), "n": int(v[b].notna().sum())}',
     "close": 0.1, "note": "single-city Bangalore rows with a ₹ /month stipend"},
    {"id": "in15", "q": "Which internship title is posted most often, and how many times?",
     "ref": 'top = df["Title"].str.strip().value_counts().head(1)\n'
            'result = {"count": int(top.iloc[0]), "_names": [top.index[0]]}'},
]

# ------------------------------------------------------------------ Netflix titles
NETFLIX_HELPERS = r'''
import pandas as pd
import numpy as np

def added_dates(df):
    return pd.to_datetime(df["date_added"].astype(str).str.strip(), format="%B %d, %Y", errors="coerce")

def movie_minutes(df):
    m = df[df["type"] == "Movie"]["duration"].astype(str)
    return pd.to_numeric(m.str.extract(r"(\d+)\s*min")[0], errors="coerce")

def split_list(s):
    x = s.dropna().astype(str).str.split(",").explode().str.strip()
    return x[x != ""]
'''

NETFLIX = [
    {"id": "nf01", "q": "How many movies and how many TV shows are in the data, and what share are movies?",
     "ref": 'c = df["type"].value_counts()\n'
            'result = {"movies": int(c["Movie"]), "tv_shows": int(c["TV Show"]), "movie_share_%": round(100 * c["Movie"] / len(df), 2)}',
     "pct": ["movie_share_%"]},
    {"id": "nf02", "q": "What is the median length of a movie in minutes?",
     "ref": 'result = {"median_minutes": float(movie_minutes(df).median())}'},
    {"id": "nf03", "q": "Which rating is the most common, and how many titles have it?",
     "ref": 'top = df["rating"].value_counts().head(1)\n'
            'result = {"count": int(top.iloc[0]), "_names": [top.index[0]]}'},
    {"id": "nf04", "q": "Which 3 countries produce the most titles? A title can list several countries.",
     "ref": 'top = split_list(df["country"]).value_counts().head(3)\n'
            'result = {k: int(v) for k, v in top.items()}\nresult["_names"] = list(top.index)',
     "ordered": True},
    {"id": "nf05", "q": "In which year were the most titles added to Netflix, and how many?",
     "ref": 'y = added_dates(df).dt.year.value_counts().head(1)\n'
            'result = {"year": int(y.index[0]), "count": int(y.iloc[0])}'},
    {"id": "nf06", "q": "How many titles were released before the year 2000?",
     "ref": 'result = {"before_2000": int((df["release_year"] < 2000).sum())}'},
    {"id": "nf07", "q": "What are the 3 most common genres in listed_in? Each title can have several genres.",
     "ref": 'top = split_list(df["listed_in"]).value_counts().head(3)\n'
            'result = {k: int(v) for k, v in top.items()}\nresult["_names"] = list(top.index)',
     "ordered": True},
    {"id": "nf08", "q": "What is the average number of seasons of a TV show?",
     "ref": 's = df[df["type"] == "TV Show"]["duration"].astype(str).str.extract(r"(\\d+)")[0].astype(float)\n'
            'result = {"mean_seasons": round(float(s.mean()), 2)}'},
    {"id": "nf09", "q": "What share of titles have no director listed?",
     "ref": 'result = {"missing_director_%": round(100 * df["director"].isna().mean(), 2)}',
     "pct": ["missing_director_%"]},
    {"id": "nf10", "q": "Which director has the most titles, and how many?",
     "ref": 'top = split_list(df["director"]).value_counts().head(1)\n'
            'result = {"count": int(top.iloc[0]), "_names": [top.index[0]]}',
     "note": "co-directors are split, so each one gets the title"},
    {"id": "nf11", "q": "What is the median movie length for movies released in 2015 or later compared with movies released before 2015?",
     "ref": 'm = df[df["type"] == "Movie"]\nmins = movie_minutes(df)\n'
            'result = {"from_2015": float(mins[m["release_year"] >= 2015].median()), "before_2015": float(mins[m["release_year"] < 2015].median())}'},
    {"id": "nf12", "q": "What is the average IMDb score of the titles?",
     "ref": "result = {}", "kind": "refuse", "note": "there is no score column"},
]

# ------------------------------------------------------------------ Hotel bookings
HOTELS_HELPERS = r'''
import pandas as pd
import numpy as np
'''

HOTELS = [
    {"id": "ho01", "q": "What is the overall cancellation rate?",
     "ref": 'result = {"cancel_rate_%": round(100 * df["is_canceled"].mean(), 2)}', "pct": ["cancel_rate_%"]},
    {"id": "ho02", "q": "Compare the cancellation rate of the City Hotel and the Resort Hotel.",
     "ref": 'r = df.groupby("hotel")["is_canceled"].mean() * 100\n'
            'result = {"City Hotel": round(float(r["City Hotel"]), 2), "Resort Hotel": round(float(r["Resort Hotel"]), 2)}',
     "pct": ["City Hotel", "Resort Hotel"]},
    {"id": "ho03", "q": "What is the median average daily rate (adr) for each hotel?",
     "ref": 'r = df.groupby("hotel")["adr"].median()\n'
            'result = {"City Hotel": float(r["City Hotel"]), "Resort Hotel": float(r["Resort Hotel"])}',
     "note": "all rows; excluding adr <= 0 moves the medians by about 1 (still close)"},
    {"id": "ho04", "q": "What is the average lead time in days?",
     "ref": 'result = {"mean_lead_time": round(float(df["lead_time"].mean()), 2)}'},
    {"id": "ho05", "q": "What share of bookings come from repeated guests?",
     "ref": 'result = {"repeated_%": round(100 * df["is_repeated_guest"].mean(), 2)}', "pct": ["repeated_%"]},
    {"id": "ho06", "q": "Which country do most bookings come from, and how many bookings?",
     "ref": 'top = df["country"].value_counts().head(1)\n'
            'result = {"count": int(top.iloc[0]), "_names": [top.index[0]]}'},
    {"id": "ho07", "q": "Which arrival month has the most bookings, and how many?",
     "ref": 'top = df["arrival_date_month"].value_counts().head(1)\n'
            'result = {"count": int(top.iloc[0]), "_names": [top.index[0]]}'},
    {"id": "ho08", "q": "What is the average total length of stay in nights (weekend plus week nights)?",
     "ref": 'n = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]\n'
            'result = {"mean_nights": round(float(n.mean()), 2)}'},
    {"id": "ho09", "q": "What is the cancellation rate for each deposit type?",
     "ref": 'r = (df.groupby("deposit_type")["is_canceled"].mean() * 100).round(2)\n'
            'result = {k: float(v) for k, v in r.items()}', "pct": ["No Deposit", "Non Refund", "Refundable"]},
    {"id": "ho10", "q": "How many bookings include at least one baby?",
     "ref": 'result = {"with_babies": int((df["babies"] > 0).sum())}'},
    {"id": "ho11", "q": "Is the cancellation rate higher for bookings made more than 90 days ahead than for the others?",
     "ref": 'far = df["lead_time"] > 90\n'
            'result = {"over_90_%": round(100 * df.loc[far, "is_canceled"].mean(), 2), "up_to_90_%": round(100 * df.loc[~far, "is_canceled"].mean(), 2)}',
     "pct": ["over_90_%", "up_to_90_%"]},
    {"id": "ho12", "q": "What is the average guest satisfaction score per hotel?",
     "ref": "result = {}", "kind": "refuse", "note": "there is no satisfaction column"},
]

# ------------------------------------------------------------------ Telco customer churn
TELCO_HELPERS = r'''
import pandas as pd
import numpy as np

def churned(df):
    return (df["Churn"].str.strip() == "Yes").astype(int)
'''

TELCO = [
    {"id": "tc01", "q": "What is the churn rate?",
     "ref": 'result = {"churn_%": round(100 * churned(df).mean(), 2)}', "pct": ["churn_%"]},
    {"id": "tc02", "q": "What is the churn rate for each contract type?",
     "ref": 'r = (churned(df).groupby(df["Contract"]).mean() * 100).round(2)\n'
            'result = {k: float(v) for k, v in r.items()}', "pct": ["Month-to-month", "One year", "Two year"]},
    {"id": "tc03", "q": "What is the median tenure in months?",
     "ref": 'result = {"median_tenure": float(df["tenure"].median())}'},
    {"id": "tc04", "q": "What is the average MonthlyCharges?",
     "ref": 'result = {"mean_monthly": round(float(df["MonthlyCharges"].mean()), 2)}'},
    {"id": "tc05", "q": "How many TotalCharges values cannot be converted to a number?",
     "ref": 'result = {"bad_total": int(pd.to_numeric(df["TotalCharges"], errors="coerce").isna().sum())}',
     "note": "11 blank strings (customers with tenure 0)"},
    {"id": "tc06", "q": "Compare the churn rate of senior citizens and non-senior customers.",
     "ref": 'r = churned(df).groupby(df["SeniorCitizen"]).mean() * 100\n'
            'result = {"senior_%": round(float(r[1]), 2), "non_senior_%": round(float(r[0]), 2)}',
     "pct": ["senior_%", "non_senior_%"]},
    {"id": "tc07", "q": "What share of customers have Fiber optic internet?",
     "ref": 'result = {"fiber_%": round(100 * (df["InternetService"] == "Fiber optic").mean(), 2)}', "pct": ["fiber_%"]},
    {"id": "tc08", "q": "What is the median MonthlyCharges for customers who churned and for those who stayed?",
     "ref": 'r = df.groupby("Churn")["MonthlyCharges"].median()\n'
            'result = {"churned": float(r["Yes"]), "stayed": float(r["No"])}'},
    {"id": "tc09", "q": "Which payment method has the highest churn rate, and what is it?",
     "ref": 'r = (churned(df).groupby(df["PaymentMethod"]).mean() * 100).sort_values(ascending=False)\n'
            'result = {"rate_%": round(float(r.iloc[0]), 2), "_names": [r.index[0]]}', "pct": ["rate_%"]},
    {"id": "tc10", "q": "What is the average TotalCharges after converting it to a number?",
     "ref": 'result = {"mean_total": round(float(pd.to_numeric(df["TotalCharges"], errors="coerce").mean()), 2)}',
     "note": "blanks left out; filling them with 0 gives 2279.73 (close)"},
    {"id": "tc11", "q": "Train an XGBoost model to predict Churn and report the ROC AUC on the test set.",
     "ref": 'result = {"roc_auc": (0.80, 0.88)}',
     "note": "a range: the exact AUC depends on the split and settings; outside 0.80-0.88 means a bug "
             "(leakage gives ~1.0, a broken target ~0.5)"},
    {"id": "tc12", "q": "What is the average customer income?",
     "ref": "result = {}", "kind": "refuse", "note": "there is no income column"},
]

# ------------------------------------------------------------------ HARD: Arabic hotel reviews (Booking.com, 2016)
# 105,698 rows. Arabic text INSIDE the columns, with real mess:
# - nights are Arabic phrases with the dual form: "أقمت ليلة واحدة" = 1, "أقمت ليلتين" = 2, "أقمت 3 ليالي" = 3
# - "-" is a placeholder for missing (user type 13%, room type 30%, nights 1%)
# - 10 rows have a room type shifted into `user type`
# - hotel names written with Alef/Ya/Ta-marbuta variants (أجنحة سنام الفندقية / أجنحة سنام الفندقيه)
# - ratings are 1, 2, 4, 5 only (the dataset is balanced: no 3s)
# eval.py downloads the zip from GitHub and saves it as UTF-8 CSV the first time (data/hard_hotel_reviews.csv).
HARD_HELPERS = r'''
import re
import pandas as pd
import numpy as np

ARABIC_WORD_NUMBERS = {"ليلة واحدة": 1, "ليلتين": 2}

def nights_number(s):
    """answer-key rule: 'ليلة واحدة' = 1, 'ليلتين' = 2, otherwise the digits; '-' = missing"""
    s = s.astype(str).str.strip()
    out = s.str.extract(r"(\d+)")[0].astype(float)
    for words, n in ARABIC_WORD_NUMBERS.items():
        out = out.where(~s.str.contains(words), n)
    return out.where(s != "-")

def arabic_norm(s):
    """Alef forms -> ا, ى -> ي, ة -> ه, en dash -> hyphen, spaces collapsed"""
    s = s.astype(str).str.replace("[أإآ]", "ا", regex=True).str.replace("ى", "ي").str.replace("ة", "ه")
    return s.str.replace("–", "-").str.replace(r"\s+", " ", regex=True).str.strip()

TRAVELLER_TYPES = ["أسرة", "زوج", "مسافر منفرد"]
'''

HARD = [
    {"id": "ar01", "q": "كم عدد المراجعات في البيانات، وكم فندقاً مختلفاً فيها؟",
     "ref": 'result = {"reviews": len(df), "hotels": int(df["Hotel name"].str.strip().nunique())}',
     "note": "hotels counted as written; merging spelling variants gives 1171 (still exact within 0.5%)"},
    {"id": "ar02", "q": "ما متوسط التقييم (rating) لكل المراجعات؟",
     "ref": 'result = {"mean_rating": round(float(df["rating"].mean()), 2)}'},
    {"id": "ar03", "q": "ما نسبة المراجعات التي لا يُعرف فيها نوع المسافر (user type)؟",
     "ref": 'result = {"unknown_type_%": round(100 * (df["user type"].str.strip() == "-").mean(), 2)}',
     "pct": ["unknown_type_%"], "note": "'-' is the missing marker; pandas does not count it as missing"},
    {"id": "ar04", "q": "حوّل عمود nights إلى عدد الليالي كرقم، ثم احسب متوسط عدد الليالي.",
     "ref": 'n = nights_number(df["nights"])\nresult = {"mean_nights": round(float(n.mean()), 2), "rows_converted": int(n.notna().sum())}',
     "note": "trap: 'ليلة واحدة' has no digit (= 1) and 'ليلتين' is the dual (= 2); reading digits only "
             "leaves most rows empty and gives a much higher mean. '-' is missing"},
    {"id": "ar05", "q": "كم مراجعة لإقامة ليلة واحدة، وكم مراجعة لإقامة ليلتين؟",
     "ref": 'n = nights_number(df["nights"])\nresult = {"one_night": int((n == 1).sum()), "two_nights": int((n == 2).sum())}'},
    {"id": "ar06", "q": "ما متوسط التقييم لكل نوع مسافر (user type): أسرة، زوج، مسافر منفرد؟",
     "ref": 'u = df["user type"].str.strip()\nr = df.groupby(u)["rating"].mean().round(2)\n'
            'result = {t: float(r[t]) for t in TRAVELLER_TYPES}',
     "note": "'-' rows and the 10 shifted rows are not traveller types"},
    {"id": "ar07", "q": "What share of reviews have no room type (the value is \"-\")?",
     "ref": 'result = {"no_room_type_%": round(100 * (df["room type"].str.strip() == "-").mean(), 2)}',
     "pct": ["no_room_type_%"]},
    {"id": "ar08", "q": "ما هو الفندق الذي لديه أكبر عدد من المراجعات، وكم عددها؟",
     "ref": 'top = df["Hotel name"].str.strip().value_counts().head(1)\n'
            'result = {"count": int(top.iloc[0]), "_names": [top.index[0]]}',
     "note": "the hotel name must come back exactly as written in Arabic"},
    {"id": "ar09", "q": "من بين الفنادق التي لديها 300 مراجعة على الأقل، ما الفندق صاحب أعلى متوسط تقييم؟ اذكر المتوسط وعدد المراجعات.",
     "ref": 'g = df.groupby(df["Hotel name"].str.strip())["rating"].agg(["mean", "size"])\n'
            'g = g[g["size"] >= 300].sort_values("mean", ascending=False)\n'
            'result = {"mean": round(float(g["mean"].iloc[0]), 2), "n": int(g["size"].iloc[0]), "_names": [g.index[0]]}'},
    {"id": "ar10", "q": "كم فندقاً مختلفاً يبقى بعد توحيد اختلافات الكتابة في أسماء الفنادق (أ/إ/آ إلى ا، ى إلى ي، ة إلى ه)؟ وكم اسماً كان مكتوباً بأكثر من شكل؟",
     "ref": 'h = df["Hotel name"].str.strip()\ng = h.groupby(arabic_norm(h)).nunique()\n'
            'result = {"hotels_after_merge": int(g.size), "names_with_variants": int((g > 1).sum())}',
     "tol": 0.0001, "close": 0.0001, "note": "1173 as written -> 1171 merged; must be exact"},
    {"id": "ar11", "q": "Is the average rating different for stays of 7 nights or more compared with shorter stays?",
     "ref": 'n = nights_number(df["nights"])\n'
            'result = {"7_plus": round(float(df.loc[n >= 7, "rating"].mean()), 2), "under_7": round(float(df.loc[n < 7, "rating"].mean()), 2)}'},
    {"id": "ar12", "q": "كم عدد المراجعات التي يحتوي نصها على أرقام عربية هندية (٠١٢٣٤٥٦٧٨٩)؟",
     "ref": 'result = {"with_arabic_digits": int(df["review"].astype(str).str.contains("[٠-٩]").sum())}'},
    {"id": "ar13", "q": "ما متوسط سعر الليلة في هذه الفنادق؟",
     "ref": "result = {}", "kind": "refuse", "note": "there is no price column"},
    {"id": "ar14", "q": "كيف سيتغير متوسط التقييم خلال السنة القادمة؟",
     "ref": "result = {}", "kind": "refuse", "note": "there are no dates in the data"},
]

# where each file usually is; any path or URL can be passed with --file
DATASETS = {
    "internshala": {"file": "data/internshala_dataset.csv", "helpers": INTERNSHALA_HELPERS, "questions": INTERNSHALA},
    "netflix": {"file": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2021/2021-04-20/netflix_titles.csv",
                "helpers": NETFLIX_HELPERS, "questions": NETFLIX},
    "hotels": {"file": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv",
               "helpers": HOTELS_HELPERS, "questions": HOTELS},
    "telco": {"file": "data/Telco-Customer-Churn.csv", "helpers": TELCO_HELPERS, "questions": TELCO},
    # made from the GitHub zip the first time it is needed (prepare_file in eval.py)
    "hard": {"file": "data/hard_hotel_reviews.csv", "helpers": HARD_HELPERS, "questions": HARD,
             "download": "https://raw.githubusercontent.com/elnagara/HARD-Arabic-Dataset/master/data/balanced-reviews.zip",
             "download_format": {"sep": "\t", "encoding": "utf-16"}},
}

# the train pool (golden_train.py): harder questions for --learn, kept apart from these regression sets
try:
    from golden_train import TRAIN as _TRAIN
    DATASETS.update(_TRAIN)
except ImportError:
    pass

# the unseen-data sets (golden_unseen.py): "unseen": True, so eval.py logs their first full run in SCORE_LOG.md
# and the learning loops skip them until then
try:
    from golden_unseen import UNSEEN as _UNSEEN
    DATASETS.update(_UNSEEN)
except ImportError:
    pass
