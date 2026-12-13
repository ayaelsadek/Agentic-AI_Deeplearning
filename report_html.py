# بيحول تقرير الاجنت لصفحة HTML واحدة فيها الرسومات في أماكنها
# usage:  from report_html import build_html_report
#         html = build_html_report(agent)        # agent.report() or agent.auto_report() must run first
import base64
import html as html_lib
import os
import re
from datetime import datetime

try:
    import markdown as md_lib
except ImportError:  # pip install markdown
    md_lib = None

CHART_MARK = re.compile(r"^\s*\[\[CHART:Q(\d+)\]\]\s*$", re.MULTILINE)


def md_to_html(text: str) -> str:
    if md_lib:
        return md_lib.markdown(text, extensions=["tables", "sane_lists"])
    return f"<pre>{html_lib.escape(text)}</pre>"


def is_arabic(text: str) -> bool:
    arabic = len(re.findall(r"[؀-ۿ]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return arabic > latin * 0.5


def image_tag(path: str) -> str:
    """the chart is embedded inside the file, so the report is one file that works anywhere"""
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="chart">'


def figure(step: dict, n: int) -> str:
    return (f'<figure>{image_tag(step["chart"])}'
            f'<figcaption>Q{n}: {html_lib.escape(step["question"])}</figcaption></figure>')


def build_html_report(agent, title: str = "Data Analysis Report") -> str:
    report = agent.last_report or ""
    steps = agent.last_report_steps or agent.steps
    has_chart = {i: s for i, s in enumerate(steps, 1) if s.get("chart") and os.path.exists(s["chart"])}
    rtl = is_arabic(report)

    # 1) the executive report: charts go where the report put [[CHART:Qn]]
    used = set()

    def place(match):
        n = int(match.group(1))
        if n in has_chart and n not in used:
            used.add(n)
            return "\n\n" + f'<div class="chart">{figure(has_chart[n], n)}</div>' + "\n\n"
        return ""

    body = md_to_html(CHART_MARK.sub(place, report))

    # charts the report did not place are not lost: they go to the appendix with their step
    # 2) appendix: every analysis step, with its answer and chart, so all questions are covered
    rows = []
    for i, s in enumerate(steps, 1):
        status = "✅" if s["status"] == "OK" else "❌"
        expl = md_to_html(s.get("explanation", "")) if s.get("explanation") else ""
        chart = figure(s, i) if i in has_chart and i not in used else (
            f'<p class="muted">Chart shown above in the report.</p>' if i in used else "")
        result = html_lib.escape(s["result"][:1500])
        rows.append(f'''
        <section class="step">
          <h3>{status} Q{i}. {html_lib.escape(s["question"])}</h3>
          <div class="expl">{expl}</div>
          {chart}
          <details><summary>Result and code</summary>
            <pre>{result}</pre>
            <pre class="code">{html_lib.escape(s.get("code", ""))}</pre>
          </details>
        </section>''')

    # 3) cleaning summary, computed by code
    cleaning = ""
    c = getattr(agent, "cleaning", None)
    if c:
        log = "".join(f"<tr><td>{html_lib.escape(str(x.get('column')))}</td>"
                      f"<td>{html_lib.escape(str(x.get('action')))}</td>"
                      f"<td>{x.get('rows_affected')}</td></tr>" for x in c["log"])
        cleaning = f'''
        <h2>Data cleaning</h2>
        <p>{c["rows_before"]} → {c["rows_after"]} rows.</p>
        <table><tr><th>Column</th><th>Fix</th><th>Rows</th></tr>{log}</table>
        <h4>Before / after</h4>{c["summary"].to_html(index=False, border=0)}'''

    df = agent.df
    meta = (f"{len(df):,} rows × {df.shape[1]} columns · {len(steps)} analyses · "
            f"{datetime.now():%Y-%m-%d}") if df is not None else ""

    return f'''<!doctype html>
<html lang="{'ar' if rtl else 'en'}" dir="{'rtl' if rtl else 'ltr'}">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html_lib.escape(title)}</title>
<style>
  :root {{ --ink:#1d2433; --muted:#6b7280; --line:#e5e7eb; --accent:#1f3a93; --bg:#fff; }}
  body {{ font-family: "Segoe UI", Tahoma, "Noto Naskh Arabic", Arial, sans-serif; color:var(--ink);
         background:var(--bg); max-width: 960px; margin: 32px auto; padding: 0 20px; line-height:1.7; }}
  h1 {{ color:var(--accent); margin-bottom:4px; }} .meta {{ color:var(--muted); margin-top:0; }}
  h2 {{ border-bottom:2px solid var(--line); padding-bottom:6px; margin-top:36px; }}
  p, li {{ unicode-bidi: plaintext; }}
  code {{ background:#f3f4f6; padding:1px 5px; border-radius:4px; direction:ltr; unicode-bidi:isolate; }}
  figure {{ margin:16px 0; text-align:center; }} figure img {{ max-width:100%; border:1px solid var(--line); border-radius:8px; }}
  figcaption {{ color:var(--muted); font-size:.9em; }}
  table {{ border-collapse:collapse; width:100%; margin:12px 0; font-size:.92em; direction:ltr; }}
  th, td {{ border:1px solid var(--line); padding:6px 8px; text-align:left; }} th {{ background:#f9fafb; }}
  .step {{ border:1px solid var(--line); border-radius:10px; padding:4px 18px 12px; margin:14px 0; page-break-inside:avoid; }}
  .muted {{ color:var(--muted); font-size:.9em; }}
  pre {{ background:#f9fafb; padding:10px; border-radius:6px; overflow-x:auto; direction:ltr; text-align:left; font-size:.85em; }}
  details summary {{ cursor:pointer; color:var(--accent); }}
  @media print {{ details {{ display:none; }} body {{ margin:0; }} }}
</style></head>
<body>
  <h1>{html_lib.escape(title)}</h1>
  <p class="meta">{meta}</p>
  {body}
  {cleaning}
  <h2>Appendix: all analyses</h2>
  {"".join(rows)}
  <p class="muted">Every number in this report was computed from the data by code. Nothing is estimated.</p>
</body></html>'''
