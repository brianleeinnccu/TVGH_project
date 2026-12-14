"""
將多組 PCA 結果的 PC1–PC2–PC3 三維圖整合在同一個網頁，並為每張圖註明：
資料來源、特徵、前處理、樣本數、各 PC 解釋變異、各 PC 主要變數、各群人數與 silhouette。

讀取既有的 pca_result.xlsx（不重新計算 PCA），借用 pca_3d_plot.py 的函式（不改動該檔）。

輸出：PCA_1122/pca_3d_all.html（需連網載入 Plotly.js）
"""
import html
import json

import numpy as np
import pandas as pd

import pca_3d_plot as p3

OUT_PATH = p3.BASE_DIR / "pca_3d_all.html"

# 每組結果的註明（資料夾 -> 說明）
SECTIONS = [
    {
        "dir": "pca_output_13features_nolog",
        "title": "13 個連續特徵（原始數值，不取 log）",
        "script": "pca_13features_nolog.py",
        "features": "年紀；認知：定向、數字串、記憶力、反向數字串、文字、解謎總分；"
                    "眼動：總體固視時間、平均固視時間、較長固視點(300–1000ms)、固視點數量；"
                    "體能：校正後最大握力；身體活動：IPAQ_TOTAL MET",
        "prep": "全部使用原始數值（不取 log）；握力 = 0（未測量）、IPAQ MET = 0 且未填問卷、"
                "眼動紀錄失敗（固視時間 = 0）皆視為缺值；認知 0 分保留；z-score 標準化；complete case",
    },
    {
        "dir": "pca_output_cog_read_eye",
        "title": "age + sex + education + cog-eye + read-eye（含性別）",
        "script": "pca_cog_read_eye_including_sex.py",
        "features": "年紀、性別（男=1/女=0）、教育年數；認知：記憶力、數字串、反向數字串、定向、文字、解謎總分；"
                    "閱讀眼動：總體閱讀時間、固視點數量",
        "prep": "未取 log、未排除極端值（含 TC-R151 閱讀時間 13276 秒）；數值 0 全部保留（認知 0 分、教育 0 年；"
                "另含 3 筆眼動紀錄失敗的固視點數量 = 0：TC-R028、PSY-R017、RCC-R007）；z-score 標準化；complete case",
    },
    {
        "dir": "pca_output_by_sex/male",
        "title": "Male（男性）— 同上特徵但移除性別",
        "script": "pca_cog_read_eye_by_sex.py",
        "features": "年紀、教育年數；認知 6 項總分；閱讀眼動：總體閱讀時間、固視點數量",
        "prep": "僅男性；於男性內 z-score 標準化；未取 log；數值 0 全部保留（含上述 3 筆眼動紀錄失敗，皆為男性）；complete case",
    },
    {
        "dir": "pca_output_by_sex/female",
        "title": "Female（女性）— 同上特徵但移除性別",
        "script": "pca_cog_read_eye_by_sex.py",
        "features": "年紀、教育年數；認知 6 項總分；閱讀眼動：總體閱讀時間、固視點數量",
        "prep": "僅女性；於女性內 z-score 標準化；未取 log；數值 0 全部保留；complete case",
    },
]


def top_loadings(result_dir, k=4) -> dict:
    L = pd.read_excel(result_dir / "pca_result.xlsx", sheet_name="Loadings(相關)", index_col=0)
    out = {}
    for pc in p3.PCS:
        s = L[pc].reindex(L[pc].abs().sort_values(ascending=False).index)[:k]
        out[pc] = "、".join(f"{v}（{w:+.2f}）" for v, w in s.items())
    return out


def build_traces(scores, stats) -> list:
    traces = []
    for t, c, _, sym in p3.groups_in(scores):
        g = scores[scores["群組"] == t]
        unc = t == p3.UNCLASSIFIED
        traces.append({
            "type": "scatter3d", "mode": "markers", "name": f"{t} (n={len(g)})", "legendgroup": t,
            "x": g["PC1"].round(3).tolist(), "y": g["PC2"].round(3).tolist(), "z": g["PC3"].round(3).tolist(),
            "text": g["編號"].astype(str).tolist(),
            "hovertemplate": f"<b>%{{text}}</b><br>{t}<br>PC1 %{{x}}<br>PC2 %{{y}}<br>PC3 %{{z}}<extra></extra>",
            "marker": {"size": 3.5 if unc else 4.5, "color": c, "symbol": sym,
                       "opacity": 0.45 if unc else 0.8, "line": {"width": 0}},
        })
        r = stats[stats["群組"] == t].iloc[0]
        traces.append({
            "type": "scatter3d", "mode": "markers", "name": f"{t} 中心", "legendgroup": t, "showlegend": False,
            "x": [round(r["PC1 中心"], 3)], "y": [round(r["PC2 中心"], 3)], "z": [round(r["PC3 中心"], 3)],
            "hovertemplate": f"<b>{t} 群中心</b><br>PC1 %{{x}}<br>PC2 %{{y}}<br>PC3 %{{z}}<extra></extra>",
            "marker": {"size": 11, "color": c, "symbol": "diamond", "line": {"width": 2, "color": "#0b0b0b"}},
        })
    return traces


def layout(evr) -> dict:
    ax = lambda p: {"title": {"text": f"{p} ({evr.get(p, 0)*100:.1f}%)"}, "gridcolor": "#e5e4e0",
                    "zerolinecolor": "#c9c8c3", "backgroundcolor": "#fcfcfb"}
    return {
        "scene": {"xaxis": ax("PC1"), "yaxis": ax("PC2"), "zaxis": ax("PC3"),
                  "camera": {"eye": {"x": 1.6, "y": -1.5, "z": 0.9}}},
        "legend": {"itemsizing": "constant", "title": {"text": "點擊隱藏／雙擊只看該群"}},
        "margin": {"l": 0, "r": 0, "t": 10, "b": 0},
        "paper_bgcolor": "#ffffff", "font": {"family": "PingFang TC, Heiti TC, sans-serif", "size": 12},
    }


def section_html(i, sec, scores, evr, stats, sil, tops) -> str:
    cum = sum(evr.get(p, 0) for p in p3.PCS) * 100
    color_of = {t: c for t, c, *_ in p3.groups_in(scores)}
    rows = "".join(
        f"<tr><td><span class='dot' style='background:{color_of[r['群組']]}'></span>{html.escape(r['群組'])}</td>"
        f"<td>{int(r['n'])}</td><td>{r['PC1 中心']:+.2f}</td><td>{r['PC2 中心']:+.2f}</td><td>{r['PC3 中心']:+.2f}</td>"
        f"<td>{'—' if pd.isna(r['平均 silhouette']) else format(r['平均 silhouette'], '+.2f')}</td></tr>"
        for _, r in stats.iterrows()
    )
    pcs = "".join(f"<li><b>{pc}（{evr.get(pc, 0)*100:.1f}%）</b>：{html.escape(tops[pc])}</li>" for pc in p3.PCS)
    return f"""
<section id="s{i}">
  <h2>{i}. {html.escape(sec['title'])}</h2>
  <div class="meta">
    <div><span>資料夾</span><code>{sec['dir']}/</code>　<span>程式</span><code>{sec['script']}</code></div>
    <div><span>特徵</span>{html.escape(sec['features'])}</div>
    <div><span>前處理</span>{html.escape(sec['prep'])}</div>
  </div>
  <div class="kpis">
    <div><b>{len(scores)}</b><small>納入人數</small></div>
    <div><b>{cum:.1f}%</b><small>PC1–PC3 累積解釋變異</small></div>
    <div><b>{sil:+.3f}</b><small>整體 silhouette（七群，PC1–PC3）</small></div>
  </div>
  <div class="row">
    <div class="plot" id="plot{i}"></div>
    <div class="side">
      <h3>各 PC 主要變數（loading 絕對值前 4）</h3><ul>{pcs}</ul>
      <h3>各群中心與 silhouette</h3>
      <table><thead><tr><th>群組</th><th>n</th><th>PC1</th><th>PC2</th><th>PC3</th><th>silhouette</th></tr></thead>
      <tbody>{rows}</tbody></table>
    </div>
  </div>
</section>"""


def main() -> None:
    sections, scripts = [], []
    for i, sec in enumerate(SECTIONS, start=1):
        d = p3.BASE_DIR / sec["dir"]
        if not (d / "pca_result.xlsx").exists():
            print(f"[略過] 找不到 {d}/pca_result.xlsx")
            continue
        scores, evr = p3.load(d)
        stats, _, sil = p3.cluster_stats(scores)
        sections.append(section_html(i, sec, scores, evr, stats, sil, top_loadings(d)))
        scripts.append(f"Plotly.newPlot('plot{i}', {json.dumps(build_traces(scores, stats), ensure_ascii=False)}, "
                       f"{json.dumps(layout(evr), ensure_ascii=False)}, {{responsive:true, displaylogo:false}});")
        print(f"{sec['dir']}: n={len(scores)}, silhouette={sil:+.3f}")

    nav = "".join(f"<a href='#s{i}'>{i}. {html.escape(s['title'].split('—')[0].strip())}</a>"
                  for i, s in enumerate(SECTIONS, start=1))
    page = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PCA 三維空間：七群分群效果比較</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
 body{{margin:0;font-family:"PingFang TC","Heiti TC",sans-serif;background:#f9f9f7;color:#0b0b0b}}
 header{{position:sticky;top:0;z-index:10;background:#fff;border-bottom:1px solid #e5e4e0;padding:12px 24px}}
 header h1{{font-size:20px;margin:0 0 6px}}
 header p{{margin:0 0 8px;color:#52514e;font-size:13px}}
 nav a{{margin-right:16px;font-size:14px;color:#2a78d6;text-decoration:none}}
 section{{background:#fff;margin:20px 24px;padding:18px 22px;border:1px solid #e5e4e0;border-radius:8px}}
 h2{{font-size:18px;margin:0 0 10px}} h3{{font-size:14px;margin:14px 0 6px}}
 .meta div{{font-size:13px;margin:3px 0;color:#333}}
 .meta span{{display:inline-block;min-width:52px;color:#52514e;font-weight:600}}
 code{{background:#f0efec;padding:1px 5px;border-radius:4px;font-size:12px}}
 .kpis{{display:flex;gap:14px;margin:12px 0}}
 .kpis div{{background:#f9f9f7;border:1px solid #e5e4e0;border-radius:6px;padding:8px 14px}}
 .kpis b{{font-size:20px;display:block}} .kpis small{{color:#52514e}}
 .row{{display:flex;gap:18px;align-items:flex-start}}
 .plot{{flex:1 1 62%;height:620px;min-width:0}}
 .side{{flex:1 1 38%;font-size:13px}}
 .side ul{{padding-left:18px;margin:4px 0}} .side li{{margin:3px 0}}
 table{{border-collapse:collapse;width:100%;font-size:12.5px}}
 th,td{{border-bottom:1px solid #e5e4e0;padding:4px 6px;text-align:right}}
 th:first-child,td:first-child{{text-align:left}}
 .dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}}
 @media(max-width:900px){{.row{{flex-direction:column}}.plot{{width:100%;height:480px;flex:none}}.side{{width:100%}}.kpis{{flex-wrap:wrap}}section{{margin:12px 8px;padding:14px}}}}
 .note{{font-size:12.5px;color:#52514e;margin:20px 24px 30px;line-height:1.7}}
</style></head><body>
<header>
 <h1>PCA 三維空間（PC1–PC2–PC3）：七群分群效果比較</h1>
 <p>資料集：智慧眼鏡總表-1151006.xlsx　｜　顏色＝決策樹流程圖七群（僅上色，不是 PCA 特徵）　｜　大菱形＝群中心　｜　拖曳旋轉、滾輪縮放、滑鼠移到點上看編號</p>
 <nav>{nav}</nav>
</header>
{''.join(sections)}
<div class="note">
 <b>判讀說明</b><br>
 ・<b>silhouette</b>：-1～1，越接近 1 表示該群的點離自己群中心近、離其他群遠；0 附近表示與其他群重疊；負值表示多數點更靠近其他群。人數 &lt; 2 的群與「未分群」不計算。<br>
 ・<b>loading</b>：變數與 PC 的相關；正負號只代表方向，不同組之間 PC 的正負方向可能相反。<br>
 ・七群由年齡分段與 1–2 個眼動閾值定義，而 PCA 反映所有特徵的整體變異，因此群中心可沿 PC1 排開，但個體高度重疊屬預期結果。<br>
 ・動態提升型、靜態閱讀型人數很少（部分組別 ≤ 6 人），其中心與 silhouette 僅供參考。
</div>
<script>{''.join(scripts)}</script>
</body></html>"""
    OUT_PATH.write_text(page, encoding="utf-8")
    print(f"輸出: {OUT_PATH}")


if __name__ == "__main__":
    main()
