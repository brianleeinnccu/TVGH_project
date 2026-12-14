"""
K-means（PC1、PC2）k = 3、k = 4：MMSE、MoCA vs 六面向認知總分（CogiEye）散布圖，依群上色。

資料：1202_new_version/dataset/智慧眼鏡總表-1151006_更新版.xlsx（經 pearson_pvalue.load_raw，原始有效值，不含補值）
群別：1202_new_version/KMeans_PC1PC2/kmeans_result.xlsx 的「各人群別」k3_群別、k4_群別
每張圖只畫兩個變數都有值的人。MMSE、MoCA 為整數，x 加 ±0.2 的隨機抖動（jitter）避免點完全重疊，
  只影響畫面位置，相關與中位數都用原始值計算。
相關：Spearman，整體與各群分別計算；附 95% 信賴區間（Fisher z，Bonett–Wright 標準誤）
顏色：k = 4 的「年長、一般」用深紫 #5b3fa8（與藍色可區分，含色盲；同 kmeans_confidence.py）
輸出：1208/散布圖_MMSE_MoCA_vs認知總分_k{k}/（k = 3、4）
  散布圖_MMSE_認知總分_k{k}.png、散布圖_MoCA_認知總分_k{k}.png、散布圖_總覽_k{k}.png、散布圖_MMSE_MoCA_vs認知總分_k{k}.xlsx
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
NAMES = {3: {"群1": "一般", "群2": "情緒困擾", "群3": "眼動負擔高"},
         4: {"群1": "年輕、認知佳", "群2": "年長、一般", "群3": "情緒困擾", "群4": "眼動負擔高"}}
COLORS = {3: {"群1": "#2a78d6", "群2": "#eb6834", "群3": "#1f9e74"},
          4: {"群1": "#2a78d6", "群2": "#5b3fa8", "群3": "#eb6834", "群4": "#1f9e74"}}
Y = "總分"
VARS = [("MMSE", "MMSE（0–30）"), ("MoCA", "MoCA（0–30）")]
JITTER = 0.2

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def fmt_p(p):
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".", 1)


def rho_ci(rho, n):
    z, se = np.arctanh(rho), np.sqrt((1 + rho ** 2 / 2) / (n - 3))
    return np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


def panel(ax, d, x, xlabel, K, small=False):
    GROUPS, NM, COL = list(NAMES[K]), NAMES[K], COLORS[K]
    rng = np.random.default_rng(42)
    xj = d[x] + rng.uniform(-JITTER, JITTER, len(d))
    res = []
    for g in GROUPS:
        m = (d["群"] == g).values
        s = d[m]
        rho, p = stats.spearmanr(s[x], s[Y])
        res.append({"變數": x, "群": f"{g} {NM[g]}", "n": len(s), f"中位數": round(s[x].median(), 1),
                    "認知總分中位數": round(s[Y].median(), 1), "Spearman ρ": round(rho, 3), "95%CI下限": round(rho_ci(rho, len(s))[0], 3),
                    "95%CI上限": round(rho_ci(rho, len(s))[1], 3), "p": float(f"{p:.3g}")})
        ax.scatter(xj[m], s[Y], s=8 if small else 18, alpha=0.55 if small else 0.6, color=COL[g],
                   edgecolors="white", linewidths=0.3 if small else 0.4, zorder=3,
                   label=f"{g} {NM[g]}（n={len(s)}）  ρ = {rho:.2f}，{fmt_p(p)}")
        ax.scatter(s[x].median(), s[Y].median(), s=110 if small else 190, marker="X", color=COL[g],
                   edgecolors="black", linewidths=1, zorder=5)
    rho, p = stats.spearmanr(d[x], d[Y])
    res.append({"變數": x, "群": "全部", "n": len(d), "中位數": round(d[x].median(), 1),
                "認知總分中位數": round(d[Y].median(), 1), "Spearman ρ": round(rho, 3),
                "95%CI下限": round(rho_ci(rho, len(d))[0], 3), "95%CI上限": round(rho_ci(rho, len(d))[1], 3),
                "p": float(f"{p:.3g}")})
    ax.set_xlim(-0.8, 30.8)
    ax.set_xticks(range(0, 31, 5))
    ax.set_xlabel(xlabel + "（點已左右抖動 ±0.2）", fontsize=9 if small else 10)
    ax.set_ylabel("六面向認知總分（0–100）", fontsize=9 if small else 10)
    ax.grid(alpha=0.25, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return res, rho, p


def main():
    assign = pd.read_excel(ASSIGN_FILE, sheet_name="各人群別")
    real = load_raw()
    assert len(real) == len(assign), "人數與群別表不一致"
    for K in KS:
        draw_k(assign, real, K)


def draw_k(assign, real, K):
    GROUPS, NM, COL = list(NAMES[K]), NAMES[K], COLORS[K]
    OUT_DIR = HERE / f"散布圖_MMSE_MoCA_vs認知總分_k{K}"
    OUT_DIR.mkdir(exist_ok=True)

    rows, points = [], {}
    fig_all, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    for (x, title), ax_all in zip(VARS, axes):
        d = pd.DataFrame({"編號": assign["編號"], "群": assign[f"k{K}_群別"], x: real[x], Y: real[Y]}).dropna()
        points[x] = d
        fig, ax = plt.subplots(figsize=(10, 7))
        res, rho, p = panel(ax, d, x, title, K)
        ax.set_title(f"K-means（PC1、PC2）k = {K}：{title} vs 認知總分（n = {len(d)}）\n"
                     f"X = 各群中位數；全部 Spearman ρ = {rho:.2f}，{fmt_p(p)}；原始有效值，不含補值", fontsize=11)
        ax.legend(frameon=False, loc="upper left", fontsize=9.5, markerscale=1.5)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"散布圖_{x}_認知總分_k{K}.png", dpi=200)
        plt.close(fig)

        panel(ax_all, d, x, title, K, small=True)
        ax_all.set_title(f"{title}\n全部 ρ = {rho:.2f}，{fmt_p(p)}（n = {len(d)}）", fontsize=11)
        rows += res

    handles = [plt.Line2D([], [], marker="o", ls="", color=COL[g], markersize=8, label=f"{g} {NM[g]}")
               for g in GROUPS]
    handles.append(plt.Line2D([], [], marker="X", ls="", color="#6b6b6b", markeredgecolor="black", markersize=10,
                              label="各群中位數"))
    fig_all.legend(handles=handles, loc="upper center", ncol=K + 1, frameon=False, bbox_to_anchor=(0.5, 0.93),
                   fontsize=10.5)
    fig_all.suptitle(f"K-means（PC1、PC2）k = {K}：MMSE、MoCA vs 六面向認知總分（Spearman ρ；原始有效值，不含補值）",
                     fontsize=13, y=0.99)
    fig_all.tight_layout(rect=(0, 0, 1, 0.88))
    fig_all.savefig(OUT_DIR / f"散布圖_總覽_k{K}.png", dpi=200)
    plt.close(fig_all)

    t = pd.DataFrame(rows)
    wide = t.pivot_table(index="變數", columns="群", values="Spearman ρ", sort=False)
    wide = wide[[f"{g} {NM[g]}" for g in GROUPS] + ["全部"]]
    note = pd.DataFrame({"說明": [
        "資料：1202_new_version/dataset/智慧眼鏡總表-1151006_更新版.xlsx，原始有效值（不含補值）；MMSE 為「測驗時MMSE」（R 欄）",
        f"群別：1202_new_version/KMeans_PC1PC2/kmeans_result.xlsx 的 k{K}_群別",
        "每張圖只用該量表與認知總分都有值的人，因此 n 不同",
        f"MMSE、MoCA 為整數，圖上 x 加 ±{JITTER} 隨機抖動避免重疊；相關與中位數用原始值",
        "相關：Spearman ρ，95% 信賴區間以 Fisher z（Bonett–Wright 標準誤）計算；X 為各群中位數",
        "MMSE、MoCA、認知總分都是 PCA 輸入，整體 ρ 含群間差異，部分來自分群方法本身",
    ]})
    with pd.ExcelWriter(OUT_DIR / f"散布圖_MMSE_MoCA_vs認知總分_k{K}.xlsx") as w:
        note.to_excel(w, sheet_name="說明", index=False)
        wide.reset_index().to_excel(w, sheet_name="Spearman總表", index=False)
        t.to_excel(w, sheet_name="各群摘要", index=False)
        for x, d in points.items():
            d.to_excel(w, sheet_name=f"資料_{x}", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            for cells in ws.columns:
                width = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells[:300])
                ws.column_dimensions[cells[0].column_letter].width = min(max(8, width + 2), 90)

    pd.set_option("display.width", 250)
    print(f"\nk = {K}")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
