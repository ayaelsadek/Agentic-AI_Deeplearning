# Unit tests for helpers.py. No Groq calls, a few seconds.
#   python test_helpers.py        (or: pytest test_helpers.py)
# Each test is a bug the agent made once (eval runs), so it cannot come back through a helper.
import os
import tempfile

import numpy as np
import pandas as pd

from helpers import (looks_like_list, is_missing, parse_check, best_threshold, binary_metrics, categorize, count_by, date_coverage, days_ago,
                     group_stats, has_item, leakage_columns, merge_case_variants, shap_importance,
                     small_cutoff, tidy_text, to_dates, to_number, top_bottom)
from helpers import (bar_chart, bin_numeric, cap_outliers, check_key, cohort_retention, compare_two, crosstab_share,
                     growth, outliers_iqr, over_time, pareto, pivot_totals, rate_by, safe_div, top_correlations)


def test_count_by_fixed_columns():
    """nf10 crash: value_counts().reset_index() column names differ across pandas versions"""
    d = pd.DataFrame({"director": ["A", "B", "A", None, "A "]})
    t = count_by(d, "director")
    assert list(t.columns) == ["director", "n", "share_%"]
    assert t.iloc[0].to_dict() == {"director": "A", "n": 3, "share_%": 60.0}  # "A " trimmed, share of ALL rows
    assert t["director"].tolist() == ["A", "B"]                              # NaN left out


def test_count_by_list_column():
    """nf04 / nf07 / Internshala skills: comma lists, each item once per row"""
    d = pd.DataFrame({"country": ["United States, India", "India", "India,  India", None, ", France"]})
    t = count_by(d, "country", sep=",")
    assert dict(zip(t["country"], t["n"])) == {"India": 3, "France": 1, "United States": 1}
    assert t["country"].iloc[0] == "India"
    assert len(count_by(d, "country", sep=",", top=2)) == 2
    assert count_by(d, "country", sep=",")["country"].iloc[1:].tolist() == ["France", "United States"]  # ties by name


def test_count_by_refuses_unsplit_list_column():
    """nf10 rerun: count_by(d, "director") without sep counted "Raúl Campos, Jan Suter" as one director"""
    d = pd.DataFrame({"director": ["Raúl Campos, Jan Suter"] * 3 + ["Jan Suter"] * 2 + ["A"] * 15,
                      "pay": ["10,000"] * 20})
    try:
        count_by(d, "director")
    except ValueError as e:
        assert "sep=','" in str(e) and "director" in str(e)
    else:
        raise AssertionError("a list column counted without sep must raise")
    assert count_by(d, "director", sep=",")["director"].iloc[1] == "Jan Suter"   # 5 titles, 2nd after A
    assert count_by(d, "director", sep=False)["director"].tolist()[1] == "Raúl Campos, Jan Suter"
    assert looks_like_list(d["pay"]) == 0.0                # "10,000" is a number, not a list
    assert looks_like_list(pd.Series(["Washington, D.C."] + ["x"] * 99)) == 0.0  # rare comma: not a list
    try:
        group_stats(d.assign(v=1.0), "director", "v")
    except ValueError:
        pass
    else:
        raise AssertionError("group_stats must refuse an unsplit list column too")


def test_count_by_several_columns():
    d = pd.DataFrame({"a": ["x", "x", "y"], "b": [1, 1, 2]})
    t = count_by(d, ["a", "b"])
    assert list(t.columns) == ["a", "b", "n", "share_%"] and t["n"].tolist() == [2, 1]


def test_has_item_special_characters():
    s = pd.Series(["C++, Python", "English Proficiency (Spoken), SEO", "C", None])
    assert has_item(s, "C++").tolist() == [True, False, False, False]
    assert has_item(s, "English Proficiency (Spoken)").tolist() == [False, True, False, False]
    assert has_item(s, "c", case=False).tolist() == [False, False, True, False]


def test_to_number():
    s = pd.Series(["₹ 10,000 - 15,000 /month", "₹ 8,000 /month", "Unpaid", "3 Months", "٢٥٠",
                   "1,234.5", "42%", "2 weeks 3 days", None, "-5", "10000 to 20000", "١٬٢٠٠"])
    v = to_number(s)
    expected = [12500, 8000, np.nan, 3, 250, 1234.5, 42, np.nan, np.nan, -5, 15000, 1200]
    assert np.allclose(v.to_numpy(dtype=float), expected, equal_nan=True), v.tolist()
    assert to_number(pd.Series(["10 - 20"]), range="low").iloc[0] == 10
    assert to_number(pd.Series([1, 2])).tolist() == [1.0, 2.0]
    assert to_number(pd.Series(["1,000,000"])).iloc[0] == 1_000_000
    assert np.isnan(to_number(pd.Series(["Not provided"])).iloc[0])  # a label is never 0


def test_to_number_arabic_words():
    """HARD ar04/ar05/ar11: 'أقمت ليلة واحدة' has no digit and 'أقمت ليلتين' is the dual; reading digits
    only left 69% of rows empty (ar05 gave 0 and 0)"""
    s = pd.Series(["أقمت ليلة واحدة", "أقمت ليلتين", "أقمت 3 ليالي", "أقمت ١١ ليلة", "-", "ثلاث ليال",
                   "three nights", "يومان", "أقمت ليلة", "واحد أو اثنين"])
    v = to_number(s)
    assert np.allclose(v.to_numpy(dtype=float), [1, 2, 3, 11, np.nan, 3, 3, 2, np.nan, np.nan], equal_nan=True), v.tolist()
    assert np.isnan(to_number(pd.Series(["Unpaid", "none", "Done"])).to_numpy(dtype=float)).all()


def test_is_missing_placeholders():
    """HARD ar03: '-' marks a missing user type; .isna() and a list without '-' gave 0%"""
    s = pd.Series(["أسرة", "-", " - ", None, "N/A", "", "غير معروف", "زوج", "?"])
    assert is_missing(s).tolist() == [False, True, True, True, True, True, True, False, True]
    assert is_missing(pd.Series([1.0, np.nan])).tolist() == [False, True]


def test_parse_check():
    raw = pd.Series(["أقمت ليلتين", "-", "قريب جدا", "قريب جدا", "أقمت 3 ليالي"])
    c = parse_check(raw, to_number(raw))
    assert (c["rows"], c["converted"], c["missing"], c["lost"]) == (5, 2, 1, 2)
    assert c["lost_examples"] == {"قريب جدا": 2} and (c["min"], c["max"]) == (2.0, 3.0)


def test_to_dates_strips_spaces():
    """nf05: " August 4, 2017" became NaT, so 17 titles were lost from the year count"""
    s = pd.Series(["August 4, 2017", " August 4, 2017", "September 25, 2021 ", None, "nonsense"])
    v = to_dates(s)
    assert v.notna().tolist() == [True, True, True, False, False]
    assert v.dt.year.iloc[1] == 2017
    assert to_dates(s, format="%B %d, %Y").notna().sum() == 3
    assert to_dates(pd.Series(["٢٠٢٤-٠١-١٥"])).iloc[0] == pd.Timestamp("2024-01-15")


def test_to_dates_refuses_relative_times():
    try:
        to_dates(pd.Series(["3 days ago", "Today", "1 week ago"]))
    except ValueError as e:
        assert "days_ago" in str(e)
    else:
        raise AssertionError("relative times must not become dates")


def test_days_ago():
    s = pd.Series(["Today", "Just now", "Yesterday", "3 days ago", "2 weeks ago", "1 month ago",
                   "5 hours ago", "30+ days ago", "منذ ٣ أيام", "a week ago", "soon", None])
    assert np.allclose(days_ago(s).to_numpy(dtype=float),
                       [0, 0, 1, 3, 14, 30, 0, 30, 3, 7, np.nan, np.nan], equal_nan=True), days_ago(s).tolist()


def test_date_coverage():
    c = date_coverage(pd.Series(["2024-01-01", "2024-03-01", None]))
    assert c == {"start": "2024-01-01", "end": "2024-03-01", "days": 60, "n_dates": 2}
    assert date_coverage(pd.Series([None]))["n_dates"] == 0


def test_small_cutoff():
    assert small_cutoff(500) == 10 and small_cutoff(2000) == 30 and small_cutoff(6594) == 66
    assert small_cutoff(pd.DataFrame({"a": range(6594)})) == 66


def test_group_stats():
    d = pd.DataFrame({"City": ["A"] * 12 + ["B"] * 3 + ["A "],
                      "pay": [10.0] * 10 + [np.nan, np.nan] + [30.0, 40.0, 50.0] + [20.0]})
    t = group_stats(d, "City", "pay")
    assert list(t.columns) == ["City", "n_rows", "n", "median", "mean", "few_rows"]
    a = t[t["City"] == "A"].iloc[0]
    assert (a["n_rows"], a["n"], a["median"], a["few_rows"]) == (13, 11, 10.0, False)
    b = t[t["City"] == "B"].iloc[0]
    assert (b["n"], b["median"], b["few_rows"]) == (3, 40.0, True)  # 16 rows -> cutoff 10
    assert t["City"].iloc[0] == "B"                                  # sorted by median
    try:
        group_stats(pd.DataFrame({"g": ["x"], "v": ["10"]}), "g", "v")
    except TypeError:
        pass
    else:
        raise AssertionError("text values must be converted first")


def test_group_stats_list_column():
    d = pd.DataFrame({"Skills": ["SEO, Python", "Python", "SEO"], "pay": [10.0, 20.0, 30.0]})
    t = group_stats(d, "Skills", "pay", sep=",", small=1)
    assert dict(zip(t["Skills"], t["median"])) == {"SEO": 20.0, "Python": 15.0}


def test_top_bottom():
    t = pd.DataFrame({"g": [f"g{i}" for i in range(30)], "n": list(range(30, 0, -1))})
    out = top_bottom(t)
    assert len(out["top"]) == 10 and len(out["bottom"]) == 10 and out["total_groups"] == 30
    assert out["top"][0]["g"] == "g0" and out["groups_with_1_or_2_rows_%"] == round(100 * 2 / 30, 2)
    assert "rows" in top_bottom(t.head(5))


def test_categorize_whole_words():
    s = pd.Series(["IT Support Intern", "Digital Marketing", "Video Editing", "Content Writing", "AI/ML Intern"])
    c = categorize(s, {"IT": ["it", "software"], "Marketing": ["marketing"], "AI": ["ai", "ml"]})
    assert c.tolist() == ["IT", "Marketing", "Other", "Other", "AI"]


def test_cleaning_helpers_keep_case():
    s = pd.Series(["MS-Excel", "  MS-Excel ", "ms-excel", "SEO", "United  States", "united states", "United States", None])
    assert tidy_text(s).tolist()[:2] == ["MS-Excel", "MS-Excel"]
    m = merge_case_variants(s)
    assert m.tolist()[:4] == ["MS-Excel", "MS-Excel", "MS-Excel", "SEO"]
    assert set(m.dropna().tolist()[4:]) == {"United States"} and pd.isna(m.iloc[-1])


def test_leakage_columns():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"Cost": rng.uniform(1, 100, 200), "Profit": rng.uniform(1, 50, 200),
                      "Noise": rng.normal(size=200)})
    d["Revenue"] = d["Cost"] + d["Profit"]
    d["Revenue_copy"] = d["Revenue"] * 1.01
    leak = leakage_columns(d, "Revenue")
    assert {"Cost", "Profit", "Revenue_copy"} <= set(leak) and "Noise" not in leak


def test_model_helpers():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"tenure": rng.uniform(0, 72, 400), "noise": rng.normal(size=400)})
    y = (rng.uniform(size=400) < 1 / (1 + np.exp((X["tenure"] - 30) / 8))).astype(int)
    from xgboost import XGBClassifier
    model = XGBClassifier(n_estimators=50, max_depth=2).fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    th = best_threshold(y, proba)
    assert 0 < th < 1
    m = binary_metrics(y, proba, th, y_train=y)
    assert set(m) == {"class_balance_%", "threshold", "accuracy_%", "roc_auc", "precision_%",
                      "recall_%", "f1_%", "recall_per_class_%"}
    assert 0 <= m["accuracy_%"] <= 100 and abs(sum(m["class_balance_%"].values()) - 100) < 0.1
    imp = shap_importance(model, X)
    assert imp["feature"].iloc[0] == "tenure" and imp["direction"].iloc[0] < 0  # longer tenure, less churn



# ------------------------------------------------------------------ analyst toolkit (optional tools)
def test_check_key():
    d = pd.DataFrame({"id": [1, 2, 2, 3, None], "name": ["A", "B ", "B", "C", "D"]})
    k = check_key(d, "id")
    assert not k["unique"] and k["repeated_keys"] == 1 and k["missing"] == 1
    assert check_key(d.dropna().drop_duplicates("id"), "id")["unique"]


def test_safe_div():
    assert np.isnan(safe_div(5, 0)) and safe_div(6, 3) == 2
    s = safe_div(pd.Series([1, 2]), pd.Series([0, 4]))
    assert np.isnan(s[0]) and s[1] == 0.5


def test_outliers():
    s = pd.Series([10, 11, 12, 13, 14, 15, 100])
    o = outliers_iqr(s)
    assert o["n_above"] == 1 and o["n_below"] == 0
    assert cap_outliers(s).max() == o["high"]
    assert outliers_iqr(pd.Series([None, "x"]))["n"] == 0


def test_bin_numeric():
    b = bin_numeric(pd.Series(range(1, 101)), bins=4)
    assert b.value_counts().tolist() == [25, 25, 25, 25]
    f = bin_numeric(pd.Series([0, 5, 12, 30, 70]), bins=[0, 12, 24, 72])
    assert f.tolist()[0] == f.tolist()[2] == "0–12" and f.tolist()[-1] == "24–72"
    assert len(bin_numeric(pd.Series([1] * 50 + [2] * 50), bins=4).cat.categories) <= 2   # ties not split


def test_rate_by():
    d = pd.DataFrame({"plan": ["A"] * 100 + ["B"] * 5, "churn": ["Yes"] * 40 + ["No"] * 60 + ["Yes"] * 5})
    t = rate_by(d, "plan", "churn", "Yes")
    assert list(t.columns) == ["plan", "n", "n_Yes", "rate_%", "ci_low_%", "ci_high_%", "few_rows"]
    a = t.set_index("plan").loc["A"]
    assert a["rate_%"] == 40.0 and a["ci_low_%"] < 40 < a["ci_high_%"]
    b = t.set_index("plan").loc["B"]
    assert b["rate_%"] == 100.0 and bool(b["few_rows"]) and b["ci_low_%"] < 60   # 5/5 is not "certain"


def test_crosstab_and_pivot():
    d = pd.DataFrame({"r": ["N", "N", "S", "S", "S"], "y": [1, 2, 1, 1, 2], "v": [10, 20, 30, 40, 50]})
    c = crosstab_share(d, "r", "y").set_index("r")
    assert c.loc["S", "1_%"] == 66.67 and c.loc["S", "n"] == 3
    p = pivot_totals(d, "r", "y", "v", "mean")
    assert p.loc["Total", "Total"] == 30.0                        # real overall mean


def test_compare_two():
    d = pd.DataFrame({"g": ["a"] * 30 + ["b"] * 30, "x": list(range(30)) + list(range(100, 130))})
    r = compare_two(d, "g", "x")
    assert r["n"] == [30, 30] and r["median_gap"] == -100.0
    assert r["p_value"] is None or r["significant"]


def test_pareto():
    d = pd.DataFrame({"p": list("AABBBC"), "rev": [50, 30, 10, 5, 3, 2]})
    t = pareto(d, "p", "rev")
    assert t["p"].tolist() == ["A", "B", "C"] and t["in_top"].tolist() == [True, False, False]
    assert t["cum_share_%"].iloc[-1] == 100.0


def test_top_correlations():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    d = pd.DataFrame({"a": a, "b": 2 * a, "c": rng.normal(size=200), "k": 1})
    t = top_correlations(d)
    assert (t.iloc[0]["a"], t.iloc[0]["b"], t.iloc[0]["r"]) == ("a", "b", 1.0)
    assert "k" not in set(t["a"]) | set(t["b"])                  # constant columns skipped


def test_growth_zero_base():
    t = growth(pd.DataFrame({"v": [0, 10, 15]}), "v")
    assert np.isnan(t["change_%"][1]) and t["change_%"][2] == 50.0


def test_over_time_partial_and_gaps():
    d = pd.DataFrame({"d": ["2024-01-15", "2024-01-20", "2024-03-01", "2024-03-10"], "s": [1, 2, 3, 4]})
    t = over_time(d, "d", "s", freq="M")
    assert t["period"].tolist() == ["2024-01", "2024-02", "2024-03"]
    assert t["s"].tolist() == [3, 0, 7] and t["n"].tolist() == [2, 0, 2]
    assert t["partial"].tolist() == [True, False, True]


def test_cohort_retention():
    d = pd.DataFrame({"u": [1, 1, 2, 2, 3], "d": pd.to_datetime(["2024-01-05", "2024-02-03", "2024-01-09",
                                                                  "2024-01-20", "2024-02-11"])})
    c = cohort_retention(d, "u", "d").set_index("cohort")
    assert c.loc["2024-01", "size"] == 2 and c.loc["2024-01", 0] == 100 and c.loc["2024-01", 1] == 50
    assert np.isnan(c.loc["2024-02", 1])                          # not observed yet, not 0


def test_bar_chart_saves():
    t = pd.DataFrame({"g": ["A", "B"], "rate_%": [30.0, 80.0], "n": [500, 4], "few_rows": [False, True],
                      "ci_low_%": [26.0, 30.0], "ci_high_%": [34.0, 96.0]})
    path = os.path.join(tempfile.mkdtemp(), "c.png")
    bar_chart(t, "g", "rate_%", ci=("ci_low_%", "ci_high_%"), unit="%", title="t", path=path)
    assert os.path.getsize(path) > 1000


def test_to_months_and_months_group():
    """demo run 8, Q4: weeks were rounded to a fake "0 months" group"""
    from helpers import months_group, to_months
    m = to_months(pd.Series(["6 Months", "6 Weeks", "1 Year", "45 days", "2-3 Months", None, "1 Week", "soon"]))
    assert m.round(2).tolist()[:5] == [6.0, 1.38, 12.0, 1.48, 2.5] and m.isna().tolist()[5] and m.iloc[7] != m.iloc[7]
    g = months_group(m)
    assert g.tolist()[:5] == ["6", "1-2", "12", "1-2", "2-3"] and g.iloc[6] == "<1" and "0" not in list(g.cat.categories)
    assert list(g.cat.categories) == ["<1", "1-2", "2-3", "6", "12"]


def test_charts_grey_small_groups_of_a_hand_made_table():
    """demo run 8, Q4: a groupby table has n but no few_rows; the bars below the data's cutoff were blue"""
    import matplotlib
    matplotlib.use("Agg")
    import helpers
    from helpers import bar_chart, line_chart, set_small_cutoff
    t = pd.DataFrame({"months": [1, 3, 24], "median": [7500.0, 9500.0, 10000.0], "n": [349, 2425, 31]})
    set_small_cutoff(66)
    try:
        fig = bar_chart(t, "months", "median", unit="₹")
        colors = [tuple(round(c, 2) for c in p.get_facecolor()[:3]) for p in fig.axes[0].patches]
        grey = tuple(round(int("B8", 16) / 255, 2) for _ in range(3))
        assert colors.count(grey) == 1  # 24 months (n=31)
        counts = pd.DataFrame({"skill": ["SQL", "Go"], "n": [500, 20]})
        fig2 = bar_chart(counts, "skill", "n")  # the bars ARE the counts: nothing is grey
        assert all(tuple(round(c, 2) for c in p.get_facecolor()[:3]) != grey for p in fig2.axes[0].patches)
        fig3 = line_chart(t, "months", "median")
        assert any("small group" in tx.get_text() for tx in fig3.axes[0].get_legend().get_texts())
    finally:
        set_small_cutoff(None)


if __name__ == "__main__":
    import sys
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("  ok   " + name)
        except ImportError as e:
            print(f"  skip {name} ({e})")
        except Exception as e:
            failed += 1
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} of {len(tests)} helper tests passed")
    sys.exit(1 if failed else 0)
