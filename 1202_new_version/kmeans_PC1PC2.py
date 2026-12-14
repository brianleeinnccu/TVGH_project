"""
以 PCA（pca_18.py，18 個特徵）的 PC1、PC2 分數做 K-means 分群。

輸入：PCA/pca_result.xlsx 的「PC分數」（PC1、PC2，未再標準化）
K-means：k = 2–10，n_init = 20，random_state = 42
選 k：輪廓係數（silhouette）最高；另以 Elbow（Kneedle：與首尾連線距離最大）作參考
各群特徵統計：用原始有效值（不含補值格；缺值判定同 pearson_pvalue.py），
  中位數、平均 ± 標準差；k = 2 用 Mann–Whitney U，k ≥ 3 用 Kruskal–Wallis；性別用卡方檢定

輸出：1202_new_version/KMeans_PC1PC2/
  kmeans_elbow_silhouette.png、kmeans_scatter_k{k}.png、kmeans_radius_k{k}.png（群邊界圓）、各群特徵統計_k{k}.png
  kmeans_result.xlsx：說明、各k指標、各群PC平均、各群半徑、各群特徵統計_k{k}、各人群別
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from pearson_pvalue import SRC, load_raw

HERE = Path(__file__).resolve().parent
PCA_FILE = HERE / "PCA" / "pca_result.xlsx"
OUT_DIR = HERE / "KMeans_PC1PC2"
PCS = ["PC1", "PC2"]
KS = range(2, 11)
EXTRA_KS = (3,)               # 除了輪廓係數最佳 k 與 Elbow k 之外，也輸出這些 k 的結果
COLORS = ["#2a78d6", "#eb6834", "#1f9e74", "#8a5cd6", "#d6a12a", "#d64f8a"]
FEATS = ["性別(男=1)", "年紀", "教育年數", "BMI", "校正後最大握力", "MMSE", "MoCA", "總分", "BSRS", "GDS",
         "注視時間百分比", "眨眼次數", "總體閱讀時間", "平均固視時間", "固視點數量", "長固視點1000ms以上",
         "IPAQ_MET", "椅子起站五次時間"]

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def elbow_k(ks, inertia):
    x = np.array(ks, float)
    y = np.array(inertia, float)
    xn = (x - x[0]) / (x[-1] - x[0])
    yn = (y - y.min()) / (y.max() - y.min())
    d = np.abs(yn - (1 - xn))            # 與首尾連線的距離（遞減曲線）
    return int(x[np.argmax(d)])


def fmt(v, dp):
    return f"{v:.{dp}f}"


def summarize(real, labels, k):
    rows = []
    groups = [f"群{c + 1}" for c in range(k)]
    for f in FEATS:
        row = {"特徵": f}
        vals = [real.loc[labels == c, f].dropna() for c in range(k)]
        if f == "性別(男=1)":
            for g, v in zip(groups, vals):
                row[g] = f"男 {int(v.sum())}/{len(v)}（{v.mean() * 100:.0f}%）" if len(v) else "—"
            tab = np.array([[int(v.sum()), int(len(v) - v.sum())] for v in vals])
            p = stats.chi2_contingency(tab[tab.sum(axis=1) > 0])[1] if (tab.sum(axis=1) > 0).sum() > 1 else np.nan
            row["檢定"] = "卡方"
        else:
            med_all = real[f].median()
            dp = 0 if abs(med_all) >= 500 else (1 if abs(med_all) >= 10 else 2)
            for g, v in zip(groups, vals):
                if len(v) == 0:
                    row[g] = "—"
                else:
                    sd = fmt(v.std(), dp) if len(v) > 1 else "—"
                    row[g] = f"{fmt(v.median(), dp)}｜{fmt(v.mean(), dp)} ± {sd}（n={len(v)}）"
            ok = [v for v in vals if len(v) > 0]
            if len(ok) < k:
                p = np.nan
            elif k == 2:
                p = stats.mannwhitneyu(*vals).pvalue
            else:
                p = stats.kruskal(*vals).pvalue
            row["檢定"] = "Mann–Whitney U" if k == 2 else "Kruskal–Wallis"
        row["p-value"] = p
        row["顯著"] = "" if np.isnan(p) else "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
        rows.append(row)
    return pd.DataFrame(rows)


def draw_table(t, sizes, path, title):
    k = len(sizes)
    show = t.copy()
    show["p-value"] = show["p-value"].map(lambda p: "—" if np.isnan(p) else "<.001" if p < .001
                                          else f"{p:.3f}".replace("0.", ".", 1))
    show = show.drop(columns=["檢定"])
    show.columns = ["特徵"] + [f"群{c + 1}（n={sizes[c]}）" for c in range(k)] + ["p", "顯著"]
    wlen = lambda s: sum(2 if ord(ch) > 127 else 1 for ch in str(s))
    widths = np.array([max(wlen(x) for x in [col] + list(show[col])) for col in show.columns], float) + 2
    fig_w = widths.sum() * 0.085 + 0.4
    fig, ax = plt.subplots(figsize=(fig_w, 0.36 * (len(show) + 1) + 1.0))
    ax.axis("off")
    tb = ax.table(cellText=show.values, colLabels=show.columns, loc="center", cellLoc="center",
                  colWidths=list(widths / widths.sum()))
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.45)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if r == 0:
            cell.set_facecolor("#dce6f1")
            cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f7f7f5")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left")
    ax.set_title(title + "\n格式：中位數｜平均 ± 標準差（n）；原始有效值，不含補值；* p<.05、** p<.01、*** p<.001",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def radius_plot(X, lab, k, sil, var, path, ids):
    """群的邊界圓：以群中心為圓心、群內最遠一人的距離為半徑（涵蓋該群所有人）"""
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(figsize=(9, 8))
    rows = []
    for c in range(k):
        m = lab == c
        cen = X[m].mean(axis=0)
        d = np.linalg.norm(X[m] - cen, axis=1)
        r_mean, r_90, r_max = d.mean(), np.percentile(d, 90), d.max()
        far = int(np.argmax(d))
        rows.append({"k": k, "群": f"群{c + 1}", "人數": int(m.sum()),
                     "群中心PC1": round(cen[0], 3), "群中心PC2": round(cen[1], 3), "最遠者": ids[m][far],
                     "平均距離": round(r_mean, 3), "中位數距離": round(float(np.median(d)), 3),
                     "第90百分位距離": round(r_90, 3), "最大距離": round(r_max, 3)})
        col = COLORS[c]
        ax.scatter(X[m, 0], X[m, 1], s=12, alpha=0.55, color=col, edgecolors="white", linewidths=0.3,
                   label=f"群{c + 1}（n={m.sum()}）  邊界半徑 {r_max:.2f}（最遠：{ids[m][far]}）")
        ax.add_patch(Circle(cen, r_max, facecolor=col, alpha=0.06, edgecolor="none"))
        ax.add_patch(Circle(cen, r_max, fill=False, edgecolor=col, lw=2))
        ax.scatter(*cen, s=170, marker="X", color=col, edgecolors="black", linewidths=1, zorder=5)
    ax.set_aspect("equal")
    ax.axhline(0, color="#6b6b6b", lw=0.6)
    ax.axvline(0, color="#6b6b6b", lw=0.6)
    ax.set_xlabel(f"PC1（{var.loc['PC1', '解釋變異%']:.1f}%）：眼動負擔高、認知低 →")
    ax.set_ylabel(f"PC2（{var.loc['PC2', '解釋變異%']:.1f}%）：情緒困擾 →")
    ax.set_title(f"K-means（PC1、PC2）k = {k} 群邊界圓（輪廓係數 {sil:.3f}）\n"
                 "圓心 = 群中心（X）；半徑 = 群內離中心最遠者的距離", fontsize=11)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return rows


def main():
    OUT_DIR.mkdir(exist_ok=True)
    sc = pd.read_excel(PCA_FILE, sheet_name="PC分數")
    var = pd.read_excel(PCA_FILE, sheet_name="解釋變異量", index_col=0)
    X = sc[PCS].values

    # 原始有效值（與 PC 分數同順序）
    raw = pd.read_excel(SRC, header=None)
    ids = raw.iloc[1:, 0].dropna().reset_index(drop=True)
    assert (ids.values == sc["編號"].values).all(), "編號順序不一致"
    real = load_raw()[FEATS]

    metrics, fits = [], {}
    for k in KS:
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
        sizes = np.bincount(km.labels_)
        metrics.append({"k": k, "inertia(SSE)": round(km.inertia_, 2),
                        "輪廓係數": round(silhouette_score(X, km.labels_), 4),
                        "最小群人數": int(sizes.min()), "各群人數": "/".join(map(str, sizes))})
        fits[k] = km
    metrics = pd.DataFrame(metrics)
    best_k = int(metrics.loc[metrics["輪廓係數"].idxmax(), "k"])
    elb = elbow_k(list(KS), metrics["inertia(SSE)"])

    # Elbow + silhouette 圖
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(metrics["k"], metrics["inertia(SSE)"], marker="o", color="#2a78d6", lw=2)
    axes[0].axvline(elb, color="#eb6834", ls="--", lw=1.2)
    axes[0].text(elb + 0.1, metrics["inertia(SSE)"].max() * 0.95, f"Elbow k = {elb}", color="#eb6834")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("inertia（群內平方和）")
    axes[0].set_title("Elbow")
    axes[1].plot(metrics["k"], metrics["輪廓係數"], marker="o", color="#2a78d6", lw=2)
    axes[1].axvline(best_k, color="#eb6834", ls="--", lw=1.2)
    for _, r in metrics.iterrows():
        axes[1].text(r["k"], r["輪廓係數"] + 0.005, f"{r['輪廓係數']:.3f}", ha="center", fontsize=8)
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("輪廓係數")
    axes[1].set_title(f"輪廓係數（最高 k = {best_k}）")
    for ax in axes:
        style(ax)
        ax.set_xticks(list(KS))
    fig.suptitle("K-means（PC1、PC2 分數）選 k")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "kmeans_elbow_silhouette.png", dpi=200)
    plt.close(fig)

    out_ks = sorted({best_k, elb, *EXTRA_KS})
    tables, centers, radii, assign = {}, [], [], sc[["Excel列號", "編號"]].copy()
    for k in out_ks:
        km = fits[k]
        # 依 PC1 平均由小到大重新編號，讓群號穩定好讀
        order = np.argsort(km.cluster_centers_[:, 0])
        remap = {old: new for new, old in enumerate(order)}
        lab = np.array([remap[l] for l in km.labels_])
        sizes = np.bincount(lab)
        assign[f"k{k}_群別"] = [f"群{l + 1}" for l in lab]
        for c in range(k):
            centers.append({"k": k, "群": f"群{c + 1}", "人數": int(sizes[c]),
                            "PC1平均": round(X[lab == c, 0].mean(), 3), "PC2平均": round(X[lab == c, 1].mean(), 3)})

        # 散布圖
        fig, ax = plt.subplots(figsize=(8.5, 6.5))
        for c in range(k):
            m = lab == c
            ax.scatter(X[m, 0], X[m, 1], s=14, alpha=0.6, color=COLORS[c], edgecolors="white", linewidths=0.3,
                       label=f"群{c + 1}（n={sizes[c]}）")
            cx, cy = X[m, 0].mean(), X[m, 1].mean()
            ax.scatter(cx, cy, s=160, marker="X", color=COLORS[c], edgecolors="black", linewidths=1, zorder=5)
        ax.axhline(0, color="#6b6b6b", lw=0.6)
        ax.axvline(0, color="#6b6b6b", lw=0.6)
        ax.set_xlabel(f"PC1（{var.loc['PC1', '解釋變異%']:.1f}%）：眼動負擔高、認知低 →")
        ax.set_ylabel(f"PC2（{var.loc['PC2', '解釋變異%']:.1f}%）：情緒困擾 →")
        sil = metrics.set_index("k").loc[k, "輪廓係數"]
        ax.set_title(f"K-means（PC1、PC2），k = {k}，輪廓係數 = {sil:.3f}（X = 群中心）")
        ax.legend(frameon=False, loc="upper left")
        style(ax)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"kmeans_scatter_k{k}.png", dpi=200)
        plt.close(fig)

        radii.extend(radius_plot(X, lab, k, sil, var, OUT_DIR / f"kmeans_radius_k{k}.png", sc["編號"].values))

        t = summarize(real, lab, k)
        tables[k] = t
        draw_table(t, sizes, OUT_DIR / f"各群特徵統計_k{k}.png", f"K-means（PC1、PC2）k = {k} 各群特徵")

    centers = pd.DataFrame(centers)
    print(pd.DataFrame(radii).to_string(index=False))
    note = pd.DataFrame({"說明": [
        f"輸入：{PCA_FILE.relative_to(HERE)} 的 PC1、PC2 分數（18 個特徵 z-score 後 PCA，未再標準化）",
        "K-means：k = 2–10，n_init = 20，random_state = 42；群號依 PC1 平均由小到大排序",
        f"輪廓係數最高 k = {best_k}；Elbow（Kneedle）建議 k = {elb}；另輸出 k = {', '.join(map(str, EXTRA_KS))} 供比較",
        f"PC1（{var.loc['PC1', '解釋變異%']:.1f}%）：長固視、平均固視、固視點數量、年紀為正；總分、MMSE、MoCA、教育為負",
        f"PC2（{var.loc['PC2', '解釋變異%']:.1f}%）：GDS、BSRS 為正；眼動、MoCA、性別(男) 為負",
        "PC1 + PC2 只解釋 18 個特徵總變異的約 27.8%，分群只反映這兩個方向",
        "各群半徑：每人到所屬群中心的歐氏距離（PC1–PC2 平面），列出平均、中位數、第 90 百分位與最大距離",
        "K-means 的實際分界是兩群中心的垂直平分線（Voronoi），半徑圓只表示群的分散程度，圓與圓重疊不代表重複歸屬",
        "各群特徵統計用原始有效值（不含補值格），每格 n 不同；k = 2 用 Mann–Whitney U，k ≥ 3 用 Kruskal–Wallis，性別用卡方",
    ]})
    with pd.ExcelWriter(OUT_DIR / "kmeans_result.xlsx") as w:
        note.to_excel(w, sheet_name="說明", index=False)
        metrics.to_excel(w, sheet_name="各k指標", index=False)
        centers.to_excel(w, sheet_name="各群PC平均", index=False)
        pd.DataFrame(radii).to_excel(w, sheet_name="各群半徑", index=False)
        for k, t in tables.items():
            tt = t.copy()
            tt["p-value"] = tt["p-value"].map(lambda p: np.nan if np.isnan(p) else float(f"{p:.3g}"))
            tt.to_excel(w, sheet_name=f"各群特徵統計_k{k}", index=False)
        pd.concat([assign, sc[PCS].round(4)], axis=1).to_excel(w, sheet_name="各人群別", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            for cells in ws.columns:
                width = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells[:300])
                ws.column_dimensions[cells[0].column_letter].width = min(max(8, width + 2), 90)

    pd.set_option("display.width", 250)
    print(metrics.to_string(index=False))
    print(f"\n輪廓係數最高 k = {best_k}；Elbow k = {elb}")
    print(centers.to_string(index=False))
    for k, t in tables.items():
        print(f"\nk = {k}")
        print(t.drop(columns=["檢定"]).round({"p-value": 4}).to_string(index=False))
    print(f"輸出: {OUT_DIR}")


if __name__ == "__main__":
    main()
