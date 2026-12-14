"""
K-means（PC1、PC2）k = 3、k = 4 各群 ReadEye 8 個眼動變數的分組點圖（中位數 + 四分位距 IQR）。
呈現方式同 1202_new_version/cognition_dotplot.py。

變數（原始有效值，不含補值；缺值判定同 1202_new_version/pearson_pvalue.py）：
  注視時間百分比、眨眼次數、總體閱讀時間、總體固視時間、平均固視時間、固視點數量、
  長固視點300-1000ms、長固視點1000ms以上
  （總體固視時間、長固視點300-1000ms 未進入 18 特徵 PCA，只在此描述）
群別：1202_new_version/KMeans_PC1PC2/kmeans_result.xlsx 的「各人群別」k3_群別、k4_群別
檢定：Kruskal–Wallis
輸出：1208/眼動變數_中位數IQR_k{3,4}.png、.xlsx
"""
import sys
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
KS = (3, 4)
VARS = [("注視時間百分比", "注視時間百分比（0–1）"), ("眨眼次數", "眨眼次數（次）"),
        ("總體閱讀時間", "總體閱讀時間（秒）"), ("總體固視時間", "總體固視時間（秒）＊"),
        ("平均固視時間", "平均固視時間（秒）"), ("固視點數量", "固視點數量（個）"),
        ("長固視點300-1000ms", "長固視點 300–1000 ms（個）＊"), ("長固視點1000ms以上", "長固視點 ≥ 1000 ms（個）")]
NAMES = {3: {"群1": "一般", "群2": "情緒困擾", "群3": "眼動負擔高"},
         4: {"群1": "年輕、認知佳", "群2": "年長、一般", "群3": "情緒困擾", "群4": "眼動負擔高"}}
COLORS = {3: ["#2a78d6", "#eb6834", "#1f9e74"],
          4: ["#2a78d6", "#8a5cd6", "#eb6834", "#1f9e74"]}   # 同 cognition_dotplot.py

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def fmt_p(p):
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".", 1)


def label(v):
    if float(v).is_integer() or abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"


def draw(real, lab, K):
    groups = [f"群{c + 1}" for c in range(K)]
    colors = COLORS[K]
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(20 if K == 4 else 17, 10.5))
    for ax, (v, title) in zip(axes.flat, VARS):
        vals = [real.loc[lab == g, v].dropna() for g in groups]
        p = stats.kruskal(*vals).pvalue
        for i, (g, x) in enumerate(zip(groups, vals)):
            q1, med, q3 = x.quantile([.25, .5, .75])
            ax.plot([i, i], [q1, q3], color=colors[i], lw=3, solid_capstyle="round")
            ax.scatter(i, med, s=110, color=colors[i], edgecolors="white", linewidths=2, zorder=3)
            ax.text(i + 0.12, med, label(med), va="center", fontsize=10, color="#0b0b0b")
            rows.append({"變數": v, "群": f"{g} {NAMES[K][g]}", "n": len(x), "中位數": round(med, 3),
                         "Q1": round(q1, 3), "Q3": round(q3, 3), "IQR": round(q3 - q1, 3),
                         "平均": round(x.mean(), 3), "標準差": round(x.std(), 3),
                         "Kruskal–Wallis p": float(f"{p:.3g}")})
        ax.set_xticks(range(K), [f"{g}\n{NAMES[K][g]}\n(n={len(x)})" for g, x in zip(groups, vals)], fontsize=9)
        ax.set_xlim(-0.5, K - 0.5)
        ax.set_title(f"{title}\nKruskal–Wallis {fmt_p(p)}", fontsize=11)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="x", length=0)
    fig.suptitle(f"K-means（PC1、PC2）k = {K} 各群眼動變數（ReadEye）：點 = 中位數，線段 = 四分位距（Q1–Q3）\n"
                 "原始有效值，不含補值；＊ = 因高度共線性（|r| ≥ 0.8）未納入 18 特徵 PCA，僅供描述", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / f"眼動變數_中位數IQR_k{K}.png", dpi=200)
    plt.close(fig)

    t = pd.DataFrame(rows)
    with pd.ExcelWriter(HERE / f"眼動變數_中位數IQR_k{K}.xlsx") as w:
        t.to_excel(w, sheet_name="中位數IQR", index=False)
        ws = w.book["中位數IQR"]
        ws.freeze_panes = "B2"
        for cells in ws.columns:
            width = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells)
            ws.column_dimensions[cells[0].column_letter].width = max(8, width + 2)
    return t


def main():
    assign = pd.read_excel(ASSIGN_FILE, sheet_name="各人群別")
    real = load_raw()
    assert len(real) == len(assign), "人數與群別表不一致"
    pd.set_option("display.width", 250)
    for K in KS:
        t = draw(real, assign[f"k{K}_群別"].values, K)
        print(f"\nk = {K}")
        print(t.pivot_table(index="變數", columns="群", values="中位數", sort=False).round(3).to_string())
        print(t.groupby("變數", sort=False)["Kruskal–Wallis p"].first().to_string())


if __name__ == "__main__":
    main()
