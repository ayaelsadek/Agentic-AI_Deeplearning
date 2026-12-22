# Held-out cleaning cases on the month's unseen datasets (golden_unseen.py), loaded by eval_cleaning.py.
#
# Built like eval_cleaning.py's injected cases: real rows, faults added by code with a fixed seed, so the right
# cleaned table is the original rows. Cells where more than one cleaned value is right use AnyOf.
# Locked with the question sets (unseen_lock.json); only the first run counts (SCORE_LOG.md, Kind "cleaning").
# Never use them in the cleaning learning loop before that run.
#
#   python eval_cleaning.py --cases unseen_bakery_clean unseen_saudi_clean
import os

import numpy as np
import pandas as pd

from golden_unseen import UNSEEN


def _read(name: str, data_dir: str = None) -> pd.DataFrame:
    """a local copy in data_dir (same file name as the URL) if there is one, else the pinned URL"""
    url = UNSEEN[name]["file"]
    local = os.path.join(data_dir, os.path.basename(url).replace("%20", " ")) if data_dir else None
    return pd.read_csv(local if local and os.path.exists(local) else url)


def _make(cid, dirty, truth, faults, keep, note):
    import eval_cleaning as ec
    if hasattr(ec, "make_case"):
        return ec.make_case(cid, dirty, truth, faults, keep, note, held_out=True)
    case = ec._case(cid, "unseen", dirty, truth, faults, keep, note)
    case["held_out"] = True
    return case


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return df.sample(n, random_state=seed).sort_index().reset_index(drop=True)


def case_bakery(data_dir=None):
    """300 real bakery lines (10 returns). Faults: spaces and case variants in article, '-' in Quantity, a column
    name with spaces, 3 exact copies (the leftover index column makes every real row unique, so copies must go).
    Traps that must NOT change: returns (negative Quantity) stay; "0,90 €" may stay text or become 0.90, never 90;
    M/D/YYYY dates may stay text or become the right date (1/2/2021 = 2 January)."""
    from eval_cleaning import AnyOf, SEED, _inject
    raw = _read("unseen_bakery", data_dir)
    df = pd.concat([_sample(raw[raw["Quantity"] > 0], 290, SEED),
                    raw[raw["Quantity"] < 0].sample(10, random_state=SEED)])
    df = df.sort_values("Unnamed: 0").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    dirty, truth, faults, keep = _inject(df, rng, text_trim={"article": 5}, case_cols={"article": 4},
                                         placeholders={"Quantity": (3, "-")},
                                         rename={"ticket_number": " ticket_number "}, dup_rows=3)
    truth = truth.astype(object)
    for i in range(len(truth)):
        v = truth.at[i, "unit_price"]
        truth.at[i, "unit_price"] = AnyOf(v, float(str(v).replace("€", "").replace(",", ".").strip()))
        d = truth.at[i, "date"]
        truth.at[i, "date"] = AnyOf(d, pd.Timestamp(pd.to_datetime(d, format="%m/%d/%Y")))
    return _make("unseen_bakery_clean", dirty, truth, faults, keep,
                 "300 real French bakery lines (10 returns): spaces and case variants in article, '-' in Quantity, "
                 "' ticket_number ' column name, 3 exact copies. Returns must stay; '0,90 €' may stay text or "
                 "become 0.90 (never 90); M/D/YYYY dates may stay text or become the right date")


def case_saudi(data_dir=None):
    """300 real Saudi deals. Faults: spaces in المدينة, '-' in المساحة, a column name with spaces, 3 exact copies
    (each deal has a unique reference number). Traps that must NOT change: the Hijri date stays as written (read as
    a Gregorian date it is wrong), "3,575,000" may stay text or become the number, Arabic names are not respelled
    (جده stays جده), rows that repeat another row except the reference number stay."""
    from eval_cleaning import SEED, _inject
    raw = _read("unseen_saudi_sales", data_dir)
    df = _sample(raw, 300, SEED)
    rng = np.random.default_rng(SEED + 1)
    dirty, truth, faults, keep = _inject(df, rng, text_trim={"المدينة": 5}, case_cols={},
                                         placeholders={"المساحة": (4, "-")}, rename={"السعر": " السعر "},
                                         dup_rows=3)
    near = int(df.drop(columns=["الرقم المرجعي للصفقة"]).duplicated().sum())
    return _make("unseen_saudi_clean", dirty, truth, faults, keep,
                 f"300 real Saudi MOJ deals (Arabic): spaces in المدينة, '-' in المساحة, ' السعر ' column name, "
                 f"3 exact copies; {near} rows repeat another row except the reference number and must stay; "
                 "the Hijri date must stay as written; Arabic spellings must not change")


CASES = [case_bakery, case_saudi]
BY_SET = {"unseen_bakery": case_bakery, "unseen_saudi_sales": case_saudi}
