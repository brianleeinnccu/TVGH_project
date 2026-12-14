"""
K-means（PC1、PC2）k = 3、k = 4 群間兩兩比較：Mann–Whitney U 檢定。

群別：1202_new_version/KMeans_PC1PC2/kmeans_result.xlsx 的「各人群別」k3_群別、k4_群別
變數：同 kmeans_PC1PC2.py 的 18 個特徵，另加總體固視時間、長固視點300-1000ms（未納入 PCA，標＊），用原始有效值（不含補值；缺值判定同 pearson_pvalue.py）
兩兩比較：
  連續變數：Mann–Whitney U（雙尾；scipy 自動選擇：有同分或樣本大時用常態近似，含連續性校正）
            → 同一變數的所有比較（k=3 為 3 個、k=4 為 6 個）以 Holm 校正
  效果量：Cliff's δ = 2U/(n1·n2) − 1（即 rank-biserial r；正值 = 前一群較高；
          |δ| < .147 可忽略、< .33 小、< .474 中、≥ .474 大）
  性別（二元）：每一對做 2×2 卡方（Yates 校正）→ Holm 校正
整體檢定：各群 Kruskal–Wallis（性別：卡方）

輸出：1208/MannWhitney_兩兩比較/
  MannWhitney_k{3,4}.xlsx：說明、p值總表、兩兩比較明細、各群描述統計
  MannWhitney_k{3,4}.png：p 值總表圖
"""
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "MannWhitney_兩兩比較"
SRC_DIR = HERE.parent / "1202_new_version"
sys.path.insert(0, str(SRC_DIR))
from pearson_pvalue import load_raw  # noqa: E402

ASSIGN_FILE = SRC_DIR / "KMeans_PC1PC2" / "kmeans_result.xlsx"
NAMES = {3: {"群1": "一般", "群2": "情緒困擾", "群3": "眼動負擔高"},
         4: {"群1": "年輕、認知佳", "群2": "年長、一般", "群3": "情緒困擾", "群4": "眼動負擔高"}}
FEATS = ["性別(男=1)", "年紀", "教育年數", "BMI", "校正後最大握力", "MMSE", "MoCA", "總分", "BSRS", "GDS",
         "注視時間百分比", "眨眼次數", "總體閱讀時間", "總體固視時間", "平均固視時間", "固視點數量",
         "長固視點300-1000ms", "長固視點1000ms以上", "IPAQ_MET", "椅子起站五次時間"]
EXTRA = {"總體固視時間", "長固視點300-1000ms"}     # 未納入 18 特徵 PCA（共線性），只做描述比較
STAR = "＊ = 因高度共線性（|r| ≥ 0.8）未納入 18 特徵 PCA，未參與分群"
SEX = "性別(男=1)"

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (m - np.arange(m))).clip(max=1)
    out = np.empty_like(p)
    out[order] = adj
    return out


def delta_size(d):
    d = abs(d)
    return "可忽略" if d < .147 else "小" if d < .33 else "中" if d < .474 else "大"


def stars(p):
    return "" if np.isnan(p) else "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def fmt_p(p):
    return "—" if np.isnan(p) else "<.001" if p < .001 else f"{p:.3f}".replace("0.", ".", 1)


def run(real, lab, K):
    groups = [f"群{c + 1}" for c in range(K)]
    names = NAMES[K]
    pairs = list(combinations(groups, 2))
    detail, summary, desc = [], [], []

    for f in FEATS:
        vals = {g: real.loc[lab == g, f].dropna().values for g in groups}
        srow = {"特徵": f}
        if f == SEX:
            tab = {g: [int(v.sum()), int(len(v) - v.sum())] for g, v in vals.items()}
            srow["整體檢定"] = "卡方"
            srow["整體p"] = stats.chi2_contingency(np.array(list(tab.values())))[1]
            raw = [stats.chi2_contingency(np.array([tab[a], tab[b]]))[1] for a, b in pairs]
            for (a, b), p, q in zip(pairs, raw, holm(raw)):
                detail.append({"特徵": f, "比較": f"{a} vs {b}", "檢定": "卡方（2×2）",
                               "前一群": f"男 {vals[a].mean() * 100:.0f}%", "後一群": f"男 {vals[b].mean() * 100:.0f}%",
                               "n1": len(vals[a]), "n2": len(vals[b]), "U": np.nan, "z": np.nan,
                               "p（未校正）": p, "p（Holm）": q, "顯著": stars(q), "Cliff's δ": np.nan, "效果量": ""})
                srow[f"{a} vs {b}"] = q
            for g, v in vals.items():
                desc.append({"特徵": f, "群": f"{g} {names[g]}", "n": len(v), "男性人數": int(v.sum()),
                             "男性比例%": round(v.mean() * 100, 1)})
        else:
            srow["整體檢定"] = "Kruskal–Wallis"
            srow["整體p"] = stats.kruskal(*vals.values()).pvalue
            res = [stats.mannwhitneyu(vals[a], vals[b], alternative="two-sided") for a, b in pairs]
            raw = [r.pvalue for r in res]
            for (a, b), r, q in zip(pairs, res, holm(raw)):
                va, vb = vals[a], vals[b]
                n1, n2 = len(va), len(vb)
                d = 2 * r.statistic / (n1 * n2) - 1
                z = stats.norm.isf(r.pvalue / 2) * np.sign(d)          # 由雙尾 p 回推的 z（方向同 δ）
                detail.append({"特徵": f, "比較": f"{a} vs {b}", "檢定": "Mann–Whitney U",
                               "前一群": f"中位數 {np.median(va):.4g}", "後一群": f"中位數 {np.median(vb):.4g}",
                               "n1": n1, "n2": n2, "U": round(r.statistic, 1), "z": round(z, 3),
                               "p（未校正）": r.pvalue, "p（Holm）": q, "顯著": stars(q),
                               "Cliff's δ": round(d, 3), "效果量": delta_size(d)})
                srow[f"{a} vs {b}"] = q
                srow[f"{a} vs {b} δ"] = round(d, 3)
            for g, v in vals.items():
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                desc.append({"特徵": f, "群": f"{g} {names[g]}", "n": len(v), "中位數": round(med, 3),
                             "Q1": round(q1, 3), "Q3": round(q3, 3), "平均": round(v.mean(), 3),
                             "標準差": round(v.std(ddof=1), 3)})
        summary.append(srow)

    detail, summary, desc = pd.DataFrame(detail), pd.DataFrame(summary), pd.DataFrame(desc)
    pair_cols = [f"{a} vs {b}" for a, b in pairs]

    # ---- 圖：p 值總表 ----
    show = pd.DataFrame({"特徵": [f + "＊" if f in EXTRA else f for f in summary["特徵"]],
                         "整體 p": [fmt_p(p) + stars(p) for p in summary["整體p"]]})
    for c in pair_cols:
        cell = []
        for _, r in summary.iterrows():
            d = r.get(f"{c} δ", np.nan)
            cell.append(fmt_p(r[c]) + stars(r[c]) + ("" if pd.isna(d) else f"（δ={d:+.2f}）"))
        a, b = c.split(" vs ")
        show[f"{a} {names[a]}\nvs\n{b} {names[b]}"] = cell
    n_pairs = len(pair_cols)
    width = 13 if K == 3 else 21
    pair_w = 0.68 / n_pairs
    fig, ax = plt.subplots(figsize=(width, 0.32 * (len(show) + 4)))
    ax.axis("off")
    tb = ax.table(cellText=show.values, colLabels=show.columns, loc="center", cellLoc="center",
                  colWidths=[0.2, 0.12] + [pair_w] * n_pairs, bbox=[0, 0, 1, 1])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9 if K == 3 else 8.5)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if r == 0:
            cell.set_facecolor("#dce6f1")
            cell.set_text_props(weight="bold")
            cell.set_height(cell.get_height() * 2.6)
        elif "*" in cell.get_text().get_text() and c >= 2:
            cell.set_facecolor("#fbe3d6")
        elif r % 2 == 0:
            cell.set_facecolor("#f7f7f5")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left")
    n = {g: int((lab == g).sum()) for g in groups}
    ax.set_title(f"K-means（PC1、PC2）k = {K} 群間兩兩比較：Mann–Whitney U（"
                 + "、".join(f"{g} n={n[g]}" for g in groups) + "）\n"
                 f"Holm 校正（每變數 {n_pairs} 個比較）；性別為卡方；δ = Cliff's delta（正 = 前一群較高）\n"
                 "整體 p：Kruskal–Wallis；* p<.05、** p<.01、*** p<.001（校正後）；淺橘底 = 兩兩比較顯著\n" + STAR,
                 fontsize=10, pad=12)
    fig.savefig(OUT_DIR / f"MannWhitney_k{K}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- Excel ----
    note = pd.DataFrame({"說明": [
        f"群別：{ASSIGN_FILE.relative_to(HERE.parent)} 的 k{K}_群別（"
        + "、".join(f"{g} {names[g]}" for g in groups) + "）",
        "變數：18 個特徵 + 總體固視時間、長固視點300-1000ms 的原始有效值（不含補值），每個比較的 n 依缺值不同",
        STAR,
        f"兩兩比較：Mann–Whitney U 檢定（雙尾；有同分時用常態近似並做連續性校正），同一變數 {n_pairs} 個比較以 Holm 校正",
        "z：由雙尾 p 回推，正負號與 δ 相同",
        "效果量 Cliff's δ = 2U/(n1·n2) − 1：正值 = 前一群較高；|δ| < .147 可忽略、< .33 小、< .474 中、≥ .474 大",
        "性別：每一對做 2×2 卡方檢定（Yates 校正），Holm 校正",
        "整體 p：Kruskal–Wallis（性別為 3×2 或 4×2 卡方）",
        "注意：群是用 PC1、PC2 分出來的，而 PC 由這 18 個特徵組成，群間差異顯著有部分是分群方法本身造成（循環論證），p 值宜作描述用",
    ]})
    s = summary.copy()
    for c in ["整體p"] + pair_cols:
        s[c + " 顯著"] = summary[c].map(stars)
        s[c] = s[c].map(lambda p: np.nan if pd.isna(p) else float(f"{p:.3g}"))
    cols = ["特徵", "整體檢定", "整體p", "整體p 顯著"]
    for c in pair_cols:
        cols += [c, c + " 顯著", c + " δ"]
    s = s[cols].rename(columns={c: c + "（Holm p）" for c in pair_cols})
    d = detail.copy()
    for c in ["p（未校正）", "p（Holm）"]:
        d[c] = d[c].map(lambda p: np.nan if pd.isna(p) else float(f"{p:.3g}"))
    with pd.ExcelWriter(OUT_DIR / f"MannWhitney_k{K}.xlsx") as w:
        note.to_excel(w, sheet_name="說明", index=False)
        s.to_excel(w, sheet_name="p值總表", index=False)
        d.to_excel(w, sheet_name="兩兩比較明細", index=False)
        desc.to_excel(w, sheet_name="各群描述統計", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            for cells in ws.columns:
                wd = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells)
                ws.column_dimensions[cells[0].column_letter].width = min(max(8, wd + 2), 90)
    return show, detail


def main():
    OUT_DIR.mkdir(exist_ok=True)
    assign = pd.read_excel(ASSIGN_FILE, sheet_name="各人群別")
    real = load_raw()
    assert len(real) == len(assign), "人數與群別表不一致"
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    for K in (3, 4):
        show, detail = run(real, assign[f"k{K}_群別"].values, K)
        show.columns = [c.replace("\n", " ") for c in show.columns]
        print(f"\n===== k = {K} =====")
        print(show.to_string(index=False))
        ns = detail[detail["p（Holm）"] >= .05]
        print("不顯著：", "無" if ns.empty else "")
        if not ns.empty:
            print(ns[["特徵", "比較", "p（Holm）", "Cliff's δ"]].to_string(index=False))


if __name__ == "__main__":
    main()
