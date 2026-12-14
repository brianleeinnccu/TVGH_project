"""
K-means（PC1、PC2）k = 3、k = 4 各群的分組點圖（中位數 + 四分位距 IQR）。

兩組變數（原始有效值，不含補值；缺值判定同 pearson_pvalue.py）：
  認知分數：總分、MMSE、MoCA
  運動面向：IPAQ_MET、椅子起站五次時間、校正後最大握力
群別：KMeans_PC1PC2/kmeans_result.xlsx 的「各人群別」k3_群別、k4_群別
檢定：Kruskal–Wallis
輸出：KMeans_PC1PC2/{認知分數,運動面向}_中位數IQR_k{3,4}.png、.xlsx
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from pearson_pvalue import load_raw

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "KMeans_PC1PC2"
KS = (3, 4)
SETS = {
    "認知分數": [("總分", "六面向認知總分（0–100）"), ("MMSE", "MMSE（0–30）"), ("MoCA", "MoCA（0–30）")],
    "運動面向": [("IPAQ_MET", "IPAQ 身體活動量（MET-分鐘/週）"),
                 ("椅子起站五次時間", "椅子起站五次時間（秒，越低越好）"),
                 ("校正後最大握力", "校正後最大握力（握力/BMI）")],
}
NAMES = {3: {"群1": "一般", "群2": "情緒困擾", "群3": "眼動負擔高"},
         4: {"群1": "年輕、認知佳", "群2": "年長、一般", "群3": "情緒困擾", "群4": "眼動負擔高"}}
COLORS = {3: ["#2a78d6", "#eb6834", "#1f9e74"],
          4: ["#2a78d6", "#8a5cd6", "#eb6834", "#1f9e74"]}   # 情緒困擾、眼動負擔高沿用 k=3 的顏色

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def fmt_p(p):
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".", 1)


def label(v):
    if float(v).is_integer() or abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"


def draw(real, lab, set_name, VARS, K):
    groups = [f"群{c + 1}" for c in range(K)]
    colors = COLORS[K]

    rows = []
    fig, axes = plt.subplots(1, len(VARS), figsize=(13 if K == 3 else 15, 5.2))
    for ax, (v, title) in zip(axes, VARS):
        vals = [real.loc[lab == g, v].dropna() for g in groups]
        p = stats.kruskal(*vals).pvalue
        for i, (g, x) in enumerate(zip(groups, vals)):
            q1, med, q3 = x.quantile([.25, .5, .75])
            ax.plot([i, i], [q1, q3], color=colors[i], lw=3, solid_capstyle="round")
            ax.scatter(i, med, s=110, color=colors[i], edgecolors="white", linewidths=2, zorder=3)
            ax.text(i + 0.12, med, label(med), va="center", fontsize=10, color="#0b0b0b")
            rows.append({"變數": v, "群": g, "n": len(x), "中位數": round(med, 2), "Q1": round(q1, 2), "Q3": round(q3, 2),
                         "IQR": round(q3 - q1, 2), "平均": round(x.mean(), 2), "標準差": round(x.std(), 2),
                         "Kruskal–Wallis p": float(f"{p:.3g}")})
        ax.set_xticks(range(K), [f"{g}\n(n={len(x)})" for g, x in zip(groups, vals)])
        ax.set_xlim(-0.5, K - 0.5)
        ax.set_title(f"{title}\nKruskal–Wallis {fmt_p(p)}", fontsize=11)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="x", length=0)
    fig.suptitle(f"K-means（PC1、PC2）k = {K} 各群{set_name}：點 = 中位數，線段 = 四分位距（Q1–Q3）\n原始有效值，不含補值",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{set_name}_中位數IQR_k{K}.png", dpi=200)
    plt.close(fig)

    t = pd.DataFrame(rows)
    with pd.ExcelWriter(OUT_DIR / f"{set_name}_中位數IQR_k{K}.xlsx") as w:
        t.to_excel(w, sheet_name="中位數IQR", index=False)
        ws = w.book["中位數IQR"]
        for cells in ws.columns:
            width = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells)
            ws.column_dimensions[cells[0].column_letter].width = max(8, width + 2)
    print(t.to_string(index=False))


def main():
    assign = pd.read_excel(OUT_DIR / "kmeans_result.xlsx", sheet_name="各人群別")
    real = load_raw()
    for K in KS:
        for set_name, vars_ in SETS.items():
            draw(real, assign[f"k{K}_群別"], set_name, vars_, K)


if __name__ == "__main__":
    main()
