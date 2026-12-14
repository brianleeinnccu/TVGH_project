"""
比較網頁：5 個 PCA 模型的「原始值」與「右偏變數取 log1p」版本並排呈現。

每個模型一個區塊：左＝原始值、右＝取 log；附比較表（解釋變異、silhouette、各 PC 主要變數）
與各群比較表（PC1 中心、silhouette）。
讀取既有 pca_result.xlsx，不重新計算；借用 pca_3d_plot.py、pca_3d_dashboard.py 的函式（不改動）。

需先執行：pca_13features.py、pca_13features_nolog.py、pca_14features_with_sex.py、
         pca_cog_read_eye_including_sex.py、pca_cog_read_eye_by_sex.py、pca_log_versions.py

輸出：PCA_1122/pca_3d_log_compare.html（需連網載入 Plotly.js）
"""
import html
import json

import pandas as pd

import pca_3d_dashboard as dash
import pca_3d_plot as p3

OUT_PATH = p3.BASE_DIR / "pca_3d_log_compare.html"

FEAT13 = ("年紀；認知：定向、數字串、記憶力、反向數字串、文字、解謎總分；"
          "眼動：總體固視時間、平均固視時間、較長固視點(300–1000ms)、固視點數量；"
          "體能：校正後最大握力；身體活動：IPAQ_TOTAL MET")
FEATCOG = "年紀、性別、教育年數；認知 6 項總分；閱讀眼動：總體閱讀時間、固視點數量"
FEATSEX = "年紀、教育年數；認知 6 項總分；閱讀眼動：總體閱讀時間、固視點數量"
ZERO = "握力 = 0、IPAQ MET = 0 且未填問卷、眼動紀錄失敗皆視為缺值"

MODELS = [
    {"title": "13 個連續特徵", "features": FEAT13, "common": ZERO + "；complete case",
     "raw": "pca_output_13features_nolog", "log": "pca_output_13features",
     "logvars": "總體固視時間、平均固視時間、較長固視點(300–1000ms)、固視點數量、IPAQ MET"},
    {"title": "13 個連續特徵 ＋ 性別", "features": "上列 13 項 ＋ 性別（男=1/女=0）",
     "common": ZERO + "；性別缺值排除；complete case",
     "raw": "pca_output_14features_with_sex", "log": "pca_output_14features_with_sex_log",
     "logvars": "總體固視時間、平均固視時間、較長固視點(300–1000ms)、固視點數量、IPAQ MET"},
    {"title": "age + sex + education + cog-eye + read-eye", "features": FEATCOG,
     "common": "未處理無效 0、未排除極端值；complete case",
     "raw": "pca_output_cog_read_eye", "log": "pca_output_cog_read_eye_log",
     "logvars": "總體閱讀時間、固視點數量"},
    {"title": "Male（男性，移除性別）", "features": FEATSEX, "common": "僅男性、於男性內標準化；未處理無效 0",
     "raw": "pca_output_by_sex/male", "log": "pca_output_by_sex_log/male",
     "logvars": "總體閱讀時間、固視點數量"},
    {"title": "Female（女性，移除性別）", "features": FEATSEX, "common": "僅女性、於女性內標準化；未處理無效 0",
     "raw": "pca_output_by_sex/female", "log": "pca_output_by_sex_log/female",
     "logvars": "總體閱讀時間、固視點數量"},
]


def summarize(rel):
    d = p3.BASE_DIR / rel
    scores, evr = p3.load(d)
    stats, _, sil = p3.cluster_stats(scores)
    return {"dir": rel, "scores": scores, "evr": evr, "stats": stats, "sil": sil, "tops": dash.top_loadings(d, k=3)}


def fmt_pct(x):
    return f"{x*100:.1f}%"


def compare_table(a, b) -> str:
    rows = [("納入人數", len(a["scores"]), len(b["scores"]))]
    for pc in p3.PCS:
        rows.append((f"{pc} 解釋變異", fmt_pct(a["evr"].get(pc, 0)), fmt_pct(b["evr"].get(pc, 0))))
    rows.append(("PC1–PC3 累積", fmt_pct(sum(a["evr"].get(p, 0) for p in p3.PCS)),
                 fmt_pct(sum(b["evr"].get(p, 0) for p in p3.PCS))))
    rows.append(("整體 silhouette", f"{a['sil']:+.3f}", f"{b['sil']:+.3f}"))
    for pc in p3.PCS:
        rows.append((f"{pc} 主要變數", html.escape(a["tops"][pc]), html.escape(b["tops"][pc])))
    body = "".join(f"<tr><th>{k}</th><td>{x}</td><td>{y}</td></tr>" for k, x, y in rows)
    return f"<table class='cmp'><thead><tr><th></th><th>原始值</th><th>取 log</th></tr></thead><tbody>{body}</tbody></table>"


def group_table(a, b) -> str:
    sa = a["stats"].set_index("群組")
    sb = b["stats"].set_index("群組")
    color = {t: c for t, c, *_ in p3.groups_in(a["scores"])}
    f = lambda v: "—" if pd.isna(v) else f"{v:+.2f}"
    rows = "".join(
        f"<tr><td><span class='dot' style='background:{color.get(g, p3.GREY)}'></span>{html.escape(g)}</td>"
        f"<td>{int(sa.loc[g, 'n'])}</td>"
        f"<td>{f(sa.loc[g, 'PC1 中心'])}</td><td>{f(sb.loc[g, 'PC1 中心']) if g in sb.index else '—'}</td>"
        f"<td>{f(sa.loc[g, '平均 silhouette'])}</td><td>{f(sb.loc[g, '平均 silhouette']) if g in sb.index else '—'}</td></tr>"
        for g in sa.index
    )
    return ("<table class='grp'><thead><tr><th rowspan=2>群組</th><th rowspan=2>n</th>"
            "<th colspan=2>PC1 中心</th><th colspan=2>平均 silhouette</th></tr>"
            "<tr><th>原始</th><th>log</th><th>原始</th><th>log</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")


def main() -> None:
    sections, scripts = [], []
    for i, m in enumerate(MODELS, start=1):
        missing = [m[k] for k in ("raw", "log") if not (p3.BASE_DIR / m[k] / "pca_result.xlsx").exists()]
        if missing:
            print(f"[略過] 模型 {i} 找不到：{missing}")
            continue
        a, b = summarize(m["raw"]), summarize(m["log"])
        for tag, r in (("a", a), ("b", b)):
            lay = dash.layout(r["evr"])
            lay["showlegend"] = tag == "b"
            scripts.append(f"Plotly.newPlot('m{i}{tag}', {json.dumps(dash.build_traces(r['scores'], r['stats']), ensure_ascii=False)}, "
                           f"{json.dumps(lay, ensure_ascii=False)}, {{responsive:true, displaylogo:false}});")
        sections.append(f"""
<section id="m{i}">
  <h2>模型 {i}：{html.escape(m['title'])}</h2>
  <div class="meta">
    <div><span>特徵</span>{html.escape(m['features'])}</div>
    <div><span>共同處理</span>{html.escape(m['common'])}；z-score 標準化</div>
    <div><span>取 log1p</span>{html.escape(m['logvars'])}（其餘變數兩版相同）</div>
    <div><span>資料夾</span>原始 <code>{m['raw']}/</code>　取 log <code>{m['log']}/</code></div>
  </div>
  <div class="pair">
    <div><h3>原始值</h3><div class="plot" id="m{i}a"></div></div>
    <div><h3>取 log</h3><div class="plot" id="m{i}b"></div></div>
  </div>
  <div class="tables">
    <div><h3>整體比較</h3>{compare_table(a, b)}</div>
    <div><h3>各群比較</h3>{group_table(a, b)}</div>
  </div>
</section>""")
        print(f"模型 {i}：原始 silhouette {a['sil']:+.3f} ／ log {b['sil']:+.3f}")

    nav = "".join(f"<a href='#m{i}'>模型 {i}</a>" for i in range(1, len(MODELS) + 1))
    page = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<title>PCA 三維空間：原始值 vs 取 log</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
 body{{margin:0;font-family:"PingFang TC","Heiti TC",sans-serif;background:#f9f9f7;color:#0b0b0b}}
 header{{position:sticky;top:0;z-index:10;background:#fff;border-bottom:1px solid #e5e4e0;padding:12px 24px}}
 header h1{{font-size:20px;margin:0 0 6px}} header p{{margin:0 0 8px;color:#52514e;font-size:13px}}
 nav a{{margin-right:16px;font-size:14px;color:#2a78d6;text-decoration:none}}
 section{{background:#fff;margin:20px 24px;padding:18px 22px;border:1px solid #e5e4e0;border-radius:8px}}
 h2{{font-size:18px;margin:0 0 10px}} h3{{font-size:14px;margin:12px 0 6px;color:#333}}
 .meta div{{font-size:13px;margin:3px 0}} .meta span{{display:inline-block;min-width:70px;color:#52514e;font-weight:600}}
 code{{background:#f0efec;padding:1px 5px;border-radius:4px;font-size:12px}}
 .pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
 .plot{{height:520px;border:1px solid #e5e4e0;border-radius:6px}}
 .tables{{display:grid;grid-template-columns:1.25fr 1fr;gap:20px}}
 table{{border-collapse:collapse;width:100%;font-size:12.5px}}
 th,td{{border-bottom:1px solid #e5e4e0;padding:4px 6px;text-align:left;vertical-align:top}}
 .cmp th:first-child{{color:#52514e;white-space:nowrap;width:110px}}
 .grp td:not(:first-child),.grp th{{text-align:center}}
 .dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}}
 .note{{font-size:12.5px;color:#52514e;margin:20px 24px 30px;line-height:1.7}}
</style></head><body>
<header>
 <h1>PCA 三維空間（PC1–PC2–PC3）：原始值 vs 右偏變數取 log</h1>
 <p>資料集：智慧眼鏡總表-1151006.xlsx　｜　顏色＝決策樹七群（僅上色）　｜　大菱形＝群中心　｜　左右兩圖各自可旋轉；圖例在右圖，點擊可隱藏群組</p>
 <nav>{nav}</nav>
</header>
{''.join(sections)}
<div class="note">
 <b>判讀說明</b><br>
 ・兩版只差在「右偏變數是否取 log1p」，其餘特徵、樣本與前處理相同，因此差異完全來自 log 轉換。<br>
 ・<b>PC 的正負方向是任意的</b>：兩版同一個 PC 的方向可能相反（例如 PC1 群中心正負號整體對調），比較時請看「主要變數」與群組的相對位置，而非正負號。<br>
 ・PC 的順序也可能互換：例如某變數在原始版自成 PC3，取 log 後可能併入 PC1 或 PC2。<br>
 ・silhouette 以七群標籤在 PC1–PC3 空間計算（人數 &lt; 2 的群與未分群不計）；越接近 1 分得越開，0 附近代表重疊。<br>
 ・模型 3–5 未處理「固視點數量 = 0」等紀錄失敗值，取 log 後這些點會落在 log 尺度的最低端。
</div>
<script>{''.join(scripts)}</script>
</body></html>"""
    OUT_PATH.write_text(page, encoding="utf-8")
    print(f"輸出: {OUT_PATH}")


if __name__ == "__main__":
    main()
