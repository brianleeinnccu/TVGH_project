"""
K-means（PC1、PC2）k = 3、k = 4 分群結果，每群畫 50%、80%、95% 三個信心層級，疊在同一張圖。

資料：1202_new_version/KMeans_PC1PC2/kmeans_result.xlsx 的「各人群別」（PC1、PC2、k3_群別、k4_群別）
兩種畫法：
  1. 信心圓（kmeans_k{k}_confidence_circle.png）
     圓心 = 群中心；半徑 = 群內每人到中心距離的第 50／80／95 百分位
     → 圓內剛好涵蓋該群 50%／80%／95% 的人（實際比例），不假設常態分布
  2. 信心橢圓（kmeans_k{k}_confidence_ellipse.png）
     以群的平均與共變異矩陣，假設二元常態，半徑 = sqrt(卡方(df=2) 的 50／80／95 百分位)
     → 會反映群的形狀與方向（拉長、傾斜）；表中另列實際落在橢圓內的比例
輸出：1208/kmeans_k{k}_confidence_circle.png、kmeans_k{k}_confidence_ellipse.png、kmeans_k{k}_confidence.xlsx（k = 3、4）
顏色：群名相同者沿用同色（情緒困擾＝橘、眼動負擔高＝綠）；k = 4 的「年長、一般」用深紫（與藍色可區分，含色盲）
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse
from scipy import stats

HERE = Path(__file__).resolve().parent
SRC_DIR = HERE.parent / "1202_new_version"
ASSIGN_FILE = SRC_DIR / "KMeans_PC1PC2" / "kmeans_result.xlsx"
PCA_FILE = SRC_DIR / "PCA" / "pca_result.xlsx"
KS = (3, 4)
NAMES = {3: {"群1": "一般", "群2": "情緒困擾", "群3": "眼動負擔高"},
         4: {"群1": "年輕、認知佳", "群2": "年長、一般", "群3": "情緒困擾", "群4": "眼動負擔高"}}
COLORS = {3: {"群1": "#2a78d6", "群2": "#eb6834", "群3": "#1f9e74"},
          4: {"群1": "#2a78d6", "群2": "#5b3fa8", "群3": "#eb6834", "群4": "#1f9e74"}}
LABEL_OFFSET = {(4, "群1"): (-10, 10, "right"), (4, "群2"): (10, -20, "left")}   # 避免中心標籤互相重疊
LEVELS = [(0.50, ":", 1.4, 0.14), (0.80, "--", 1.6, 0.09), (0.95, "-", 2.0, 0.05)]   # (信心度, 線型, 線寬, 填色透明度)

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def ellipse_params(X, level):
    cov = np.cov(X, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    r = np.sqrt(stats.chi2.ppf(level, df=2))
    width, height = 2 * r * np.sqrt(vals)
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    return width, height, angle, cov


def inside_ellipse(X, cen, cov, level):
    d = X - cen
    md2 = np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d)      # 馬氏距離平方
    return md2 <= stats.chi2.ppf(level, df=2)


def base_plot(df, var, title, k):
    GROUPS, COL = list(NAMES[k]), COLORS[k]
    fig, ax = plt.subplots(figsize=(10, 8.5))
    for g in GROUPS:
        m = df[f"k{k}_群別"] == g
        ax.scatter(df.loc[m, "PC1"], df.loc[m, "PC2"], s=10, alpha=0.35, color=COL[g],
                   edgecolors="white", linewidths=0.3, zorder=2)
    ax.axhline(0, color="#6b6b6b", lw=0.6, zorder=1)
    ax.axvline(0, color="#6b6b6b", lw=0.6, zorder=1)
    ax.set_xlabel(f"PC1（{var.loc['PC1', '解釋變異%']:.1f}%）：眼動負擔高、認知低 →")
    ax.set_ylabel(f"PC2（{var.loc['PC2', '解釋變異%']:.1f}%）：情緒困擾 →")
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)
    return fig, ax


def legends(ax, df, label_extra, k):
    grp = [Line2D([], [], marker="o", ls="", color=COLORS[k][g], markersize=8,
                  label=f"{g} {NAMES[k][g]}（n={(df[f'k{k}_群別'] == g).sum()}）{label_extra.get(g, '')}")
           for g in NAMES[k]]
    lev = [Line2D([], [], color="#3a3a3a", ls=ls, lw=lw, label=f"{int(p * 100)}%") for p, ls, lw, _ in LEVELS]
    l1 = ax.legend(handles=grp, title="群別", frameon=False, loc="upper left", fontsize=9.5)
    ax.add_artist(l1)
    ax.legend(handles=lev, title="信心度", frameon=False, loc="upper right", fontsize=9.5)


def label_center(ax, cen, g, k):
    ax.scatter(*cen, s=170, marker="X", color=COLORS[k][g], edgecolors="black", linewidths=1, zorder=6)
    dx, dy, ha = LABEL_OFFSET.get((k, g), (8, 8, "left"))
    ax.annotate(f"{g} {NAMES[k][g]}", cen, xytext=(dx, dy), textcoords="offset points", fontsize=10, ha=ha,
                color="#0b0b0b", weight="bold", zorder=7,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))


def main():
    df = pd.read_excel(ASSIGN_FILE, sheet_name="各人群別")
    var = pd.read_excel(PCA_FILE, sheet_name="解釋變異量", index_col=0)
    for k in KS:
        draw_k(df, var, k)


def draw_k(df, var, k):
    GROUPS, COL, NM = list(NAMES[k]), COLORS[k], NAMES[k]
    rows = []

    # ---- 1. 信心圓（距離百分位） ----
    fig, ax = base_plot(df, var, f"K-means（PC1、PC2）k = {k}：各群 50%、80%、95% 信心圓\n"
                                 "圓心 = 群中心（X）；半徑 = 群內到中心距離的百分位（圓內實際涵蓋該比例的人）", k)
    for g in GROUPS:
        X = df.loc[df[f"k{k}_群別"] == g, ["PC1", "PC2"]].values
        cen = X.mean(axis=0)
        dist = np.linalg.norm(X - cen, axis=1)
        for p, ls, lw, a in LEVELS:
            r = np.percentile(dist, p * 100)
            ax.add_patch(Circle(cen, r, facecolor=COL[g], alpha=a, edgecolor="none", zorder=3))
            ax.add_patch(Circle(cen, r, fill=False, edgecolor=COL[g], ls=ls, lw=lw, zorder=4))
            rows.append({"畫法": "信心圓", "群": f"{g} {NM[g]}", "人數": len(X), "信心度": f"{int(p * 100)}%",
                         "中心PC1": round(cen[0], 3), "中心PC2": round(cen[1], 3), "半徑": round(r, 3),
                         "實際涵蓋比例%": round((dist <= r).mean() * 100, 1)})
        label_center(ax, cen, g, k)
    legends(ax, df, {}, k)
    fig.tight_layout()
    fig.savefig(HERE / f"kmeans_k{k}_confidence_circle.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- 2. 信心橢圓（二元常態） ----
    fig, ax = base_plot(df, var, f"K-means（PC1、PC2）k = {k}：各群 50%、80%、95% 信心橢圓\n"
                                 "以各群平均與共變異矩陣（假設二元常態）；括號 = 實際落在 95% 橢圓內的比例", k)
    extra = {}
    for g in GROUPS:
        X = df.loc[df[f"k{k}_群別"] == g, ["PC1", "PC2"]].values
        cen = X.mean(axis=0)
        for p, ls, lw, a in LEVELS:
            w, h, ang, cov = ellipse_params(X, p)
            ax.add_patch(Ellipse(cen, w, h, angle=ang, facecolor=COL[g], alpha=a, edgecolor="none", zorder=3))
            ax.add_patch(Ellipse(cen, w, h, angle=ang, fill=False, edgecolor=COL[g], ls=ls, lw=lw, zorder=4))
            cover = inside_ellipse(X, cen, cov, p).mean() * 100
            rows.append({"畫法": "信心橢圓", "群": f"{g} {NM[g]}", "人數": len(X), "信心度": f"{int(p * 100)}%",
                         "中心PC1": round(cen[0], 3), "中心PC2": round(cen[1], 3),
                         "長軸半長": round(w / 2, 3), "短軸半長": round(h / 2, 3), "傾斜角度°": round(ang, 1),
                         "實際涵蓋比例%": round(cover, 1)})
            if p == 0.95:
                extra[g] = f"（95% 橢圓實際涵蓋 {cover:.1f}%）"
        label_center(ax, cen, g, k)
    legends(ax, df, extra, k)
    fig.tight_layout()
    fig.savefig(HERE / f"kmeans_k{k}_confidence_ellipse.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    t = pd.DataFrame(rows)
    with pd.ExcelWriter(HERE / f"kmeans_k{k}_confidence.xlsx") as w:
        t.to_excel(w, sheet_name="信心圓與橢圓", index=False)
        ws = w.book["信心圓與橢圓"]
        for cells in ws.columns:
            width = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells)
            ws.column_dimensions[cells[0].column_letter].width = max(8, width + 2)
    pd.set_option("display.width", 250)
    print(f"\nk = {k}")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
