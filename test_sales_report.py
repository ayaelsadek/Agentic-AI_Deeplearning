# Tests for sales_report.py and agent.sales_report(). No model calls: the model is a fake that returns fixed text.
#   python test_sales_report.py        (or: pytest test_sales_report.py)
import os
import re
import tempfile

import pandas as pd

from privacy import hide_personal
from sales_columns import confirm, match_columns
from sales_pack import run_pack
from sales_report import check_summary, drop_unbacked, render_report, summary_prompt, tr
from test_sales_pack import salla_like


def _pack():
    safe, info = hide_personal(salla_like())
    return run_pack(safe, confirm(match_columns(safe), {"customer": "جوال العميل"})), info


def test_arabic_report_is_rtl_and_has_the_numbers():
    pack, info = _pack()
    html = render_report(pack, "ar", currency="ر.س", privacy_columns=info["columns"])
    assert '<html lang="ar" dir="rtl">' in html
    assert "1,130 ر.س" in html and "282.50 ر.س" in html      # net revenue and average order
    assert "تقرير المبيعات" in html and "الإلغاءات والمرتجعات" in html
    assert "يحتاج 6 أشهر مكتملة، والبيانات فيها 1" in html   # a skipped metric, its reason in Arabic
    assert "تم استبدال أسماء العملاء" in html               # the privacy line
    for real in ("0551234567", "sara@example.com", "سارة", "خالد"):
        assert real not in html
    assert "<svg" in html and "<script" not in html          # charts are inline SVG, the file runs nothing


def test_english_report_and_extras():
    pack, _ = _pack()
    html = render_report(pack, "en", summary="- Net revenue was 1,130.", currency="SAR",
                         extras=[{"question": "Which city cancels most?", "answer": "- Jeddah: 1 of 2 orders"}])
    assert '<html lang="en" dir="ltr">' in html
    assert "Net revenue was 1,130." in html and "Which city cancels most?" in html
    assert "needs 6 full months, the data has 1" in html


def test_every_arabic_note_is_translated():
    """a data note or skip reason left in English inside an Arabic report is a missing pattern in AR_TEXT"""
    notes = ["2 summary row(s) (Total / الإجمالي) left out: they would count the sales twice",
             "'إجمالي الطلب' is the order total repeated on each line: counted once per order",
             "order numbers starting with C are credit notes: they reverse earlier sales, so they are taken off revenue "
             "(net) and reported under cancellations; other letter prefixes (A) are adjustments, left out of sales",
             "1,336 lines with a negative quantity and no money (stock write-offs) are left out",
             "fee / postage lines (POSTAGE, Manual) count as revenue but not as products",
             "135,080 of 541,909 rows (24.9%) have no customer: customer metrics use the rest",
             "needs at least 180 days of data, it covers 69", "needs a customer column (id, phone or email)"]
    for n in notes:
        assert not re.search(r"[A-Za-z]{4,}", re.sub(r"\(.*?\)|'.*?'|Total|POSTAGE|Manual", "", tr(n, "ar"))), n


def test_check_summary_catches_made_up_numbers():
    pack, _ = _pack()
    good = "- صافي الإيرادات 1,130 ر.س من 4 طلبات، بمتوسط 282.5 للطلب.\n- طلب ملغي واحد بقيمة 150."
    assert check_summary(good, pack) == []
    bad = "- الإيرادات 1,130.\n- نتوقع 2,500 الشهر القادم."
    assert check_summary(bad, pack) == ["2,500"]
    assert drop_unbacked(bad, pack) == "- الإيرادات 1,130."
    assert check_summary("- Revenue ١٬١٣٠ in 2026, top 3 products.", pack) == []  # Arabic digits, years, small counts


def test_summary_prompt_has_only_the_facts():
    pack, _ = _pack()
    system, user = summary_prompt(pack, "ar")
    assert "ONLY the numbers" in system and "Arabic" in user and "1130.0" in user
    assert "0551234567" not in user and "سارة" not in user


def test_agent_sales_report_rewrites_then_drops_unbacked_lines():
    import data_analyst_agent as daa
    agent = daa.DataAnalystAgent(api_key="test-no-calls")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "orders.csv")
        salla_like().to_csv(path, index=False)
        agent.load_data(path, "csv")
    assert agent.df["جوال العميل"].iloc[0] == "phone 0001"   # hidden at load time
    replies = iter(["- الإيرادات 1,130.\n- نتوقع 9,999 الشهر القادم.",       # first draft: one made-up number
                    "- الإيرادات 1,130.\n- نتوقع 8,888 الشهر القادم."])      # the rewrite still has one
    prompts = []
    agent.generate = lambda system, user, temperature=0.3: (prompts.append(user), next(replies))[1]
    mapping = confirm(match_columns(agent.df), {"customer": "جوال العميل"})
    with tempfile.TemporaryDirectory() as tmp:
        out = agent.sales_report(mapping, "Arabic", path=os.path.join(tmp, "r.html"), currency="ر.س",
                                 extras=[{"question": "q ok", "explanation": "- a", "status": "OK"},
                                         {"question": "q failed", "explanation": "- b", "status": "FAILED"}])
        html = open(out["path"], encoding="utf-8").read()
    assert len(prompts) == 2 and "9,999" in prompts[1]        # the rewrite was told which number was wrong
    assert out["summary"] == "- الإيرادات 1,130." and out["unbacked"] == ["8,888"]
    assert "8,888" not in html and "q ok" in html and "q failed" not in html
    for p in prompts:
        assert "0551234567" not in p and "sara@example.com" not in p


def test_online_retail_report_renders():
    path = os.path.join(os.environ.get("SALES_DATA", "/mnt/project-files/datasets"), "online_retail_full.csv.gz")
    if not os.path.exists(path):
        raise ImportError(f"{path} not found")
    o = pd.read_csv(path, dtype={"InvoiceNo": str, "StockCode": str})
    pack = run_pack(o, confirm(match_columns(o)))
    for lang in ("ar", "en"):
        html = render_report(pack, lang, currency="£")
        assert "9,758,810 £" in html and "2011-12" in html
        assert html.count("<svg") == 3                         # months, weekdays, top products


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
    print(f"{len(tests) - failed} of {len(tests)} sales report tests passed")
    sys.exit(1 if failed else 0)
