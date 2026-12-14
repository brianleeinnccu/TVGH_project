"""
將 PCA 結果畫成 PC1–PC2–PC3 三維空間，檢視七群的分群效果。

讀取既有 PCA 輸出資料夾中的 pca_result.xlsx（工作表「PC分數」「解釋變異量」），不重新計算 PCA。
預設處理 PCA_1122 底下所有含 pca_result.xlsx 的輸出資料夾；也可指定：
    python3 pca_3d_plot.py pca_output_13features pca_output_by_sex/male

每個資料夾輸出：
  pca_3d_static.png       : 3D 散佈圖 + 三個 2D 投影（PC1-PC2、PC1-PC3、PC2-PC3），含各群中心
  pca_3d_interactive.html : 可旋轉、縮放、點選圖例隱藏群組的互動 3D 圖（需連網載入 Plotly.js）
  pca_3d_cluster_stats.xlsx : 各群在 PC1–PC3 的中心、離散度、silhouette 與群中心距離
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples

BASE_DIR = Path(__file__).resolve().parent
plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

TYPE_ORDER = ["專注閱讀型", "高效靜態型", "動態提升型", "複合活動型",
              "靜態閱讀型", "數位使用型", "螢幕觀賞型"]
UNCLASSIFIED = "未分群"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
PLOTLY_SYMBOLS = ["circle", "square", "diamond", "cross", "circle-open", "x", "square-open"]
GREY = "#bdbcb6"
PCS = ["PC1", "PC2", "PC3"]


def load(result_dir: Path):
    xlsx = result_dir / "pca_result.xlsx"
    scores = pd.read_excel(xlsx, sheet_name="PC分數")
    var = pd.read_excel(xlsx, sheet_name="解釋變異量")
    group_col = "七群分類" if "七群分類" in scores.columns else "決策樹分類"
    scores["群組"] = scores[group_col].fillna(UNCLASSIFIED)
    evr = dict(zip(var["PC"], var["解釋變異比例"]))
    return scores, evr


def groups_in(scores):
    present = set(scores["群組"])
    out = [(t, c, m, s) for t, c, m, s in zip(TYPE_ORDER, COLORS, MARKERS, PLOTLY_SYMBOLS) if t in present]
    if UNCLASSIFIED in present:
        out.append((UNCLASSIFIED, GREY, "o", "circle"))
    return out


# ---------------------------------------------------------------- 統計
def cluster_stats(scores) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    labeled = scores[scores["群組"] != UNCLASSIFIED]
    counts = labeled["群組"].value_counts()
    usable = labeled[labeled["群組"].isin(counts[counts >= 2].index)]
    X = usable[PCS].to_numpy()
    sil = silhouette_samples(X, usable["群組"]) if usable["群組"].nunique() >= 2 else np.full(len(usable), np.nan)
    usable = usable.assign(silhouette=sil)

    rows = []
    for t, *_ in groups_in(scores):
        g = scores[scores["群組"] == t]
        cen = g[PCS].mean()
        rows.append({
            "群組": t, "n": len(g),
            "PC1 中心": cen["PC1"], "PC2 中心": cen["PC2"], "PC3 中心": cen["PC3"],
            "群內平均距離（到中心）": np.linalg.norm(g[PCS] - cen, axis=1).mean(),
            "平均 silhouette": usable.loc[usable["群組"] == t, "silhouette"].mean() if t != UNCLASSIFIED else np.nan,
        })
    stats = pd.DataFrame(rows)
    cen = stats.set_index("群組")[["PC1 中心", "PC2 中心", "PC3 中心"]]
    dist = pd.DataFrame(np.linalg.norm(cen.values[:, None] - cen.values[None], axis=2),
                        index=cen.index, columns=cen.index)
    return stats, dist, float(np.nanmean(sil)) if len(sil) else np.nan


# ---------------------------------------------------------------- 靜態圖
def plot_static(scores, evr, stats, path: Path, title: str) -> None:
    lab = {p: f"{p} ({evr.get(p, 0)*100:.1f}%)" for p in PCS}
    G = groups_in(scores)
    fig = plt.figure(figsize=(15, 11))

    ax = fig.add_subplot(2, 2, 1, projection="3d")
    for t, c, m, _ in G:
        g = scores[scores["群組"] == t]
        ax.scatter(g["PC1"], g["PC2"], g["PC3"], s=14 if t == UNCLASSIFIED else 18, color=c, marker=m,
                   alpha=0.35 if t == UNCLASSIFIED else 0.7, edgecolors="white", linewidths=0.3,
                   label=f"{t} (n={len(g)})")
    for t, c, m, _ in G:
        r = stats[stats["群組"] == t].iloc[0]
        ax.scatter(r["PC1 中心"], r["PC2 中心"], r["PC3 中心"], s=180, color=c, marker=m,
                   edgecolors="black", linewidths=1.2, depthshade=False)
    ax.set_xlabel(lab["PC1"]); ax.set_ylabel(lab["PC2"]); ax.set_zlabel(lab["PC3"])
    ax.view_init(elev=22, azim=-58)
    ax.set_title("3D：PC1–PC2–PC3（大標記＝群中心）")

    for k, (a, b) in enumerate([("PC1", "PC2"), ("PC1", "PC3"), ("PC2", "PC3")], start=2):
        ax2 = fig.add_subplot(2, 2, k)
        for t, c, m, _ in G:
            g = scores[scores["群組"] == t]
            ax2.scatter(g[a], g[b], s=12 if t == UNCLASSIFIED else 16, color=c, marker=m,
                        alpha=0.35 if t == UNCLASSIFIED else 0.6, edgecolors="white", linewidths=0.3)
            r = stats[stats["群組"] == t].iloc[0]
            ax2.scatter(r[f"{a} 中心"], r[f"{b} 中心"], s=160, color=c, marker=m,
                        edgecolors="black", linewidths=1.2, zorder=5)
        ax2.axhline(0, color="#c9c8c3", lw=0.8, zorder=0)
        ax2.axvline(0, color="#c9c8c3", lw=0.8, zorder=0)
        ax2.set_xlabel(lab[a]); ax2.set_ylabel(lab[b])
        ax2.set_title(f"投影：{a}–{b}")
        for s in ("top", "right"):
            ax2.spines[s].set_visible(False)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 8), frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 0.965), markerscale=1.6)
    fig.suptitle(title, fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- 互動 HTML
def plot_html(scores, evr, stats, path: Path, title: str) -> None:
    traces = []
    for t, c, _, sym in groups_in(scores):
        g = scores[scores["群組"] == t]
        traces.append({
            "type": "scatter3d", "mode": "markers", "name": f"{t} (n={len(g)})",
            "x": g["PC1"].round(3).tolist(), "y": g["PC2"].round(3).tolist(), "z": g["PC3"].round(3).tolist(),
            "text": g["編號"].astype(str).tolist(),
            "hovertemplate": f"<b>%{{text}}</b><br>{t}<br>PC1 %{{x}}<br>PC2 %{{y}}<br>PC3 %{{z}}<extra></extra>",
            "marker": {"size": 3.5 if t == UNCLASSIFIED else 4.5, "color": c, "symbol": sym,
                       "opacity": 0.45 if t == UNCLASSIFIED else 0.8, "line": {"width": 0}},
            "legendgroup": t,
        })
        r = stats[stats["群組"] == t].iloc[0]
        traces.append({
            "type": "scatter3d", "mode": "markers", "name": f"{t} 中心", "showlegend": False,
            "x": [round(r["PC1 中心"], 3)], "y": [round(r["PC2 中心"], 3)], "z": [round(r["PC3 中心"], 3)],
            "hovertemplate": f"<b>{t} 群中心</b><br>PC1 %{{x}}<br>PC2 %{{y}}<br>PC3 %{{z}}<extra></extra>",
            "marker": {"size": 11, "color": c, "symbol": "diamond", "line": {"width": 2, "color": "#0b0b0b"}},
            "legendgroup": t,
        })
    ax = lambda p: {"title": {"text": f"{p} ({evr.get(p, 0)*100:.1f}%)"}, "gridcolor": "#e5e4e0",
                    "zerolinecolor": "#c9c8c3", "backgroundcolor": "#fcfcfb"}
    layout = {
        "title": {"text": title, "x": 0.5},
        "scene": {"xaxis": ax("PC1"), "yaxis": ax("PC2"), "zaxis": ax("PC3")},
        "legend": {"itemsizing": "constant", "title": {"text": "點圖例可隱藏 / 雙擊只看該群"}},
        "margin": {"l": 0, "r": 0, "t": 50, "b": 0},
        "paper_bgcolor": "#fcfcfb", "font": {"family": "PingFang TC, Heiti TC, sans-serif"},
    }
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"><title>{title}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>body{{margin:0;background:#fcfcfb}}#plot{{width:100vw;height:100vh}}</style></head>
<body><div id="plot"></div>
<script>Plotly.newPlot("plot", {json.dumps(traces, ensure_ascii=False)}, {json.dumps(layout, ensure_ascii=False)},
{{responsive:true, displaylogo:false}});</script></body></html>"""
    path.write_text(html, encoding="utf-8")


def process(result_dir: Path) -> None:
    scores, evr = load(result_dir)
    stats, dist, sil = cluster_stats(scores)
    name = str(result_dir.relative_to(BASE_DIR))
    title = f"PCA 三維空間（{name}，n={len(scores)}）"

    plot_static(scores, evr, stats, result_dir / "pca_3d_static.png", title)
    plot_html(scores, evr, stats, result_dir / "pca_3d_interactive.html", title)
    with pd.ExcelWriter(result_dir / "pca_3d_cluster_stats.xlsx") as w:
        stats.to_excel(w, sheet_name="各群中心與離散度", index=False)
        dist.to_excel(w, sheet_name="群中心距離")
        pd.DataFrame({"指標": ["整體 silhouette（PC1–PC3，n≥2 的群）", "PC1–PC3 累積解釋變異"],
                      "值": [sil, sum(evr.get(p, 0) for p in PCS)]}).to_excel(w, sheet_name="整體", index=False)

    pd.set_option("display.width", 200)
    print(f"\n========== {name}  n={len(scores)}  PC1–PC3 累積 {sum(evr.get(p,0) for p in PCS)*100:.1f}% ==========")
    print(stats.round(2).to_string(index=False))
    print(f"整體 silhouette = {sil:.3f}")


def main() -> None:
    dirs = [BASE_DIR / a for a in sys.argv[1:]] or sorted(p.parent for p in BASE_DIR.glob("pca_output*/**/pca_result.xlsx"))
    for d in dirs:
        process(d)


if __name__ == "__main__":
    main()
