"""
K-means（PC1、PC2）k = 3 的群間兩兩比較。

群別：1202_new_version/KMeans_PC1PC2/kmeans_result.xlsx 的「各人群別」k3_群別
變數：同 kmeans_PC1PC2.py 的 18 個特徵，用原始有效值（不含補值；缺值判定同 pearson_pvalue.py）
兩兩比較（群1 vs 群2、群1 vs 群3、群2 vs 群3）：
  主要：每一對各做一次 Kruskal–Wallis（兩組時等同 Mann–Whitney U 的卡方近似）
        → 同一變數的 3 個比較以 Holm 校正
  對照：Dunn's test（用三群合併排序的等級，含同分校正）→ Holm 校正
  效果量：Cliff's delta（正值 = 前一群較高；|δ| < .147 可忽略、< .33 小、< .474 中、≥ .474 大）
  性別：每一對做 2×2 卡方 → Holm 校正
整體檢定：三群 Kruskal–Wallis（性別：卡方），與 kmeans_PC1PC2.py 結果相同，附上對照

輸出：1208/
  kmeans_k3_pairwise.xlsx：說明、整體與兩兩p值總表、兩兩比較明細、各群描述統計
  kmeans_k3_pairwise.png：p 值總表圖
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
SRC_DIR = HERE.parent / "1202_new_version"
sys.path.insert(0, str(SRC_DIR))
from pearson_pvalue import load_raw  # noqa: E402

ASSIGN_FILE = SRC_DIR / "KMeans_PC1PC2" / "kmeans_result.xlsx"
K = 3
GROUPS = [f"群{c + 1}" for c in range(K)]
NAMES = {"群1": "一般", "群2": "情緒困擾", "群3": "眼動負擔高"}
PAIRS = list(combinations(GROUPS, 2))
FEATS = ["性別(男=1)", "年紀", "教育年數", "BMI", "校正後最大握力", "MMSE", "MoCA", "總分", "BSRS", "GDS",
         "注視時間百分比", "眨眼次數", "總體閱讀時間", "平均固視時間", "固視點數量", "長固視點1000ms以上",
         "IPAQ_MET", "椅子起站五次時間"]

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    adj = np.maximum.accumulate(pv[order] * (m - np.arange(m))).clip(max=1)
    tmp = np.empty_like(pv)
    tmp[order] = adj
    out[ok] = tmp
    return out


def dunn(vals):
    """Dunn's test（雙尾，含同分校正），回傳 {(i, j): (z, p)}"""
    allv = np.concatenate(vals)
    n = len(allv)
    ranks = stats.rankdata(allv)
    _, ties = np.unique(allv, return_counts=True)
    tie_term = (ties ** 3 - ties).sum() / (12 * (n - 1))
    mean_r, sizes, start = [], [], 0
    for v in vals:
        mean_r.append(ranks[start:start + len(v)].mean())
        sizes.append(len(v))
        start += len(v)
    res = {}
    for i, j in combinations(range(len(vals)), 2):
        se = np.sqrt((n * (n + 1) / 12 - tie_term) * (1 / sizes[i] + 1 / sizes[j]))
        z = (mean_r[i] - mean_r[j]) / se
        res[(i, j)] = (z, 2 * stats.norm.sf(abs(z)))
    return res


def cliffs_delta(a, b):
    u = stats.mannwhitneyu(a, b).statistic          # a 的 U
    return 2 * u / (len(a) * len(b)) - 1


def delta_size(d):
    d = abs(d)
    return "可忽略" if d < .147 else "小" if d < .33 else "中" if d < .474 else "大"


def stars(p):
    return "" if np.isnan(p) else "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def fmt_p(p):
    return "—" if np.isnan(p) else "<.001" if p < .001 else f"{p:.3f}".replace("0.", ".", 1)


def main():
    assign = pd.read_excel(ASSIGN_FILE, sheet_name="各人群別")
    real = load_raw()
    assert len(real) == len(assign), "人數與群別表不一致"
    lab = assign[f"k{K}_群別"].values

    detail, summary, desc = [], [], []
    for f in FEATS:
        vals = [real.loc[lab == g, f].dropna().values for g in GROUPS]
        idx = {g: i for i, g in enumerate(GROUPS)}
        srow = {"特徵": f}

        if f == "性別(男=1)":
            tab = np.array([[int(v.sum()), int(len(v) - v.sum())] for v in vals])
            srow["整體檢定"] = "卡方"
            srow["整體p"] = stats.chi2_contingency(tab)[1]
            raw_p = [stats.chi2_contingency(tab[[idx[a], idx[b]]])[1] for a, b in PAIRS]
            adj = holm(raw_p)
            for (a, b), p, q in zip(PAIRS, raw_p, adj):
                va, vb = vals[idx[a]], vals[idx[b]]
                detail.append({"特徵": f, "比較": f"{a} vs {b}", "檢定": "卡方（2×2）",
                               f"{a}": f"男 {va.mean() * 100:.0f}%", f"{b}": f"男 {vb.mean() * 100:.0f}%",
                               "n1": len(va), "n2": len(vb), "統計量": np.nan, "p（未校正）": p,
                               "p（Holm）": q, "顯著": stars(q),
                               "Dunn z": np.nan, "Dunn p（Holm）": np.nan,
                               "Cliff's δ": np.nan, "效果量": ""})
                srow[f"{a} vs {b}"] = q
            for g, v in zip(GROUPS, vals):
                desc.append({"特徵": f, "群": g, "n": len(v), "男性人數": int(v.sum()),
                             "男性比例%": round(v.mean() * 100, 1)})
        else:
            srow["整體檢定"] = "Kruskal–Wallis"
            srow["整體p"] = stats.kruskal(*vals).pvalue
            kw = [stats.kruskal(vals[idx[a]], vals[idx[b]]) for a, b in PAIRS]
            raw_p = [r.pvalue for r in kw]
            adj = holm(raw_p)
            dn = dunn(vals)
            dn_adj = holm([dn[(idx[a], idx[b])][1] for a, b in PAIRS])
            for (a, b), r, q, dq in zip(PAIRS, kw, adj, dn_adj):
                va, vb = vals[idx[a]], vals[idx[b]]
                d = cliffs_delta(va, vb)
                detail.append({"特徵": f, "比較": f"{a} vs {b}", "檢定": "Kruskal–Wallis（兩組）",
                               f"{a}": f"中位數 {np.median(va):.4g}", f"{b}": f"中位數 {np.median(vb):.4g}",
                               "n1": len(va), "n2": len(vb), "統計量": round(r.statistic, 3),
                               "p（未校正）": r.pvalue, "p（Holm）": q, "顯著": stars(q),
                               "Dunn z": round(dn[(idx[a], idx[b])][0], 3), "Dunn p（Holm）": dq,
                               "Cliff's δ": round(d, 3), "效果量": delta_size(d)})
                srow[f"{a} vs {b}"] = q
                srow[f"{a} vs {b} δ"] = round(d, 3)
            for g, v in zip(GROUPS, vals):
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                desc.append({"特徵": f, "群": g, "n": len(v), "中位數": round(med, 3), "Q1": round(q1, 3),
                             "Q3": round(q3, 3), "平均": round(v.mean(), 3), "標準差": round(v.std(ddof=1), 3)})
        summary.append(srow)

    detail = pd.DataFrame(detail)
    # 明細表的群欄位整理成「前一群／後一群」
    detail["前一群"] = detail.apply(lambda r: r[r["比較"].split(" vs ")[0]], axis=1)
    detail["後一群"] = detail.apply(lambda r: r[r["比較"].split(" vs ")[1]], axis=1)
    detail = detail[["特徵", "比較", "檢定", "前一群", "後一群", "n1", "n2", "統計量", "p（未校正）", "p（Holm）",
                     "顯著", "Dunn z", "Dunn p（Holm）", "Cliff's δ", "效果量"]]
    summary = pd.DataFrame(summary)
    desc = pd.DataFrame(desc)

    # ---- 圖：p 值總表 ----
    pair_cols = [f"{a} vs {b}" for a, b in PAIRS]
    show = pd.DataFrame({"特徵": summary["特徵"],
                         "整體 p": [fmt_p(p) + stars(p) for p in summary["整體p"]]})
    for c in pair_cols:
        cell = []
        for _, r in summary.iterrows():
            p = r[c]
            d = r.get(f"{c} δ", np.nan)
            txt = fmt_p(p) + stars(p)
            if not pd.isna(d):
                txt += f"（δ={d:+.2f}）"
            cell.append(txt)
        a, b = c.split(" vs ")
        show[f"{a}{NAMES[a]} vs {b}{NAMES[b]}"] = cell
    fig, ax = plt.subplots(figsize=(13, 0.32 * (len(show) + 1)))
    ax.axis("off")
    tb = ax.table(cellText=show.values, colLabels=show.columns, loc="center", cellLoc="center",
                  colWidths=[0.2, 0.12, 0.23, 0.23, 0.23], bbox=[0, 0, 1, 1])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if r == 0:
            cell.set_facecolor("#dce6f1")
            cell.set_text_props(weight="bold")
        elif "*" in cell.get_text().get_text() and c >= 2:
            cell.set_facecolor("#fbe3d6")
        elif r % 2 == 0:
            cell.set_facecolor("#f7f7f5")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left")
    n = np.bincount([GROUPS.index(g) for g in lab], minlength=K)
    ax.set_title(f"K-means（PC1、PC2）k = 3 群間兩兩比較（群1 n={n[0]}、群2 n={n[1]}、群3 n={n[2]}）\n"
                 "兩兩：Kruskal–Wallis（兩組），Holm 校正（每變數 3 個比較）；性別為卡方；"
                 "δ = Cliff's delta（正 = 前一群較高）\n* p<.05、** p<.01、*** p<.001（校正後）", fontsize=10, pad=12)
    fig.savefig(HERE / "kmeans_k3_pairwise.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- Excel ----
    note = pd.DataFrame({"說明": [
        f"群別：{ASSIGN_FILE.relative_to(HERE.parent)} 的 k3_群別（群1 一般、群2 情緒困擾、群3 眼動負擔高）",
        "變數：18 個特徵的原始有效值（不含補值），每個比較的 n 依缺值不同",
        "主要：每一對群各做一次 Kruskal–Wallis（兩組，等同 Mann–Whitney U 的卡方近似），同一變數 3 個比較以 Holm 校正",
        "對照：Dunn's test（三群合併排序，含同分校正），Holm 校正；結論應與主要方法一致",
        "效果量 Cliff's delta：正值 = 前一群較高；|δ| < .147 可忽略、< .33 小、< .474 中、≥ .474 大",
        "性別：每一對做 2×2 卡方檢定（含 Yates 校正），Holm 校正",
        "注意：群是用 PC1、PC2 分出來的，而 PC 由這 18 個特徵組成，群間差異顯著有部分是分群方法本身造成（循環論證），p 值宜作描述用",
    ]})
    with pd.ExcelWriter(HERE / "kmeans_k3_pairwise.xlsx") as w:
        note.to_excel(w, sheet_name="說明", index=False)
        s = summary.copy()
        for c in ["整體p"] + pair_cols:
            s[c] = s[c].map(lambda p: np.nan if pd.isna(p) else float(f"{p:.3g}"))
            s[c + " 顯著"] = summary[c].map(stars)
        s = s[["特徵", "整體檢定", "整體p", "整體p 顯著"]
              + [x for c in pair_cols for x in (c, c + " 顯著", c + " δ")]]
        s.columns = [c.replace(" vs ", " vs ") + ("（Holm p）" if c in pair_cols else "") for c in s.columns]
        s.to_excel(w, sheet_name="p值總表", index=False)
        d = detail.copy()
        for c in ["p（未校正）", "p（Holm）", "Dunn p（Holm）"]:
            d[c] = d[c].map(lambda p: np.nan if pd.isna(p) else float(f"{p:.3g}"))
        d.to_excel(w, sheet_name="兩兩比較明細", index=False)
        desc.to_excel(w, sheet_name="各群描述統計", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            for cells in ws.columns:
                width = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells)
                ws.column_dimensions[cells[0].column_letter].width = min(max(8, width + 2), 90)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(show.to_string(index=False))
    # Dunn 與兩兩 KW 結論不一致的地方
    diff = detail[(detail["p（Holm）"] < .05) != (detail["Dunn p（Holm）"] < .05)]
    diff = diff[diff["檢定"] != "卡方（2×2）"]
    print("\n兩兩 KW 與 Dunn 結論不一致：", "無" if diff.empty else "")
    if not diff.empty:
        print(diff[["特徵", "比較", "p（Holm）", "Dunn p（Holm）"]].to_string(index=False))
    print(f"輸出: {HERE}")


if __name__ == "__main__":
    main()
