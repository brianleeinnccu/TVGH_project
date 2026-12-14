"""
依性別分層（Male / Female）分別做 PCA。
特徵同 pca_cog_read_eye.py，但移除 sex（共 10 個，各性別內各自標準化）：
  age、education、
  cog-eye  : 記憶力_總分、數字串_總分、反向數字串_總分、定向_總分、文字_總分、解謎_總分
  read-eye : 總體閱讀時間(秒)、固視點數量

不改動 pca_cog_read_eye.py，只借用其資料讀取與設定。

輸出（PCA_1122/pca_output_by_sex/）：
  male/   、female/ 各自含：
      pca_result.xlsx、pca_scree.png、pca_scores_PC1_PC2.png、pca_loadings_heatmap.png
  pca_sex_comparison.xlsx   : 兩性別解釋變異量、PC1–PC4 loadings 並列
  pca_scree_male_female.png : 兩性別陡坡圖並排
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import PCA_1122.pca_cog_read_eye_including_sex as base

OUT_DIR = base.BASE_DIR / "pca_output_by_sex"
FEATURES = [f for f in base.FEATURES if f != "sex"]
SEXES = {"male": ("Male（男性）", 1), "female": ("Female（女性）", 0)}
COLORS, MARKERS, TYPE_ORDER = base.COLORS, base.MARKERS, base.TYPE_ORDER
UNCLASSIFIED, TEXT_SECONDARY = base.UNCLASSIFIED, base.TEXT_SECONDARY


# ---------------------------------------------------------------- 圖表（同原樣式，標題加上性別）
def _clean_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def draw_scree(ax, evr: np.ndarray, title: str) -> None:
    pcs = np.arange(1, len(evr) + 1)
    cum = np.cumsum(evr) * 100
    ax.bar(pcs, evr * 100, color=COLORS[0], width=0.6, label="各 PC 解釋變異 (%)")
    ax.plot(pcs, cum, color=COLORS[1], marker="o", lw=2, ms=6, label="累積解釋變異 (%)")
    for x, y in zip(pcs[:4], cum[:4]):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=9, color=TEXT_SECONDARY)
    ax.set_xticks(pcs, [f"PC{i}" for i in pcs])
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.set_title(title)
    ax.grid(axis="y", color="#e5e4e0", lw=0.8)
    ax.set_axisbelow(True)
    _clean_axes(ax)
    ax.legend(frameon=False, loc="center right")


def plot_scree(evr, path, title):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    draw_scree(ax, evr, title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_scores(scores, evr, path, title):
    fig, ax = plt.subplots(figsize=(9, 6.5))
    other = scores[scores["七群分類"] == UNCLASSIFIED]
    if len(other):
        ax.scatter(other["PC1"], other["PC2"], s=18, color="#bdbcb6", alpha=0.6,
                   linewidths=0, label=f"{UNCLASSIFIED} (n={len(other)})")
    for t, c, m in zip(TYPE_ORDER, COLORS, MARKERS):
        sub = scores[scores["七群分類"] == t]
        if len(sub):
            ax.scatter(sub["PC1"], sub["PC2"], s=28, color=c, marker=m, alpha=0.8,
                       edgecolors="white", linewidths=0.6, label=f"{t} (n={len(sub)})")
    ax.axhline(0, color="#c9c8c3", lw=0.8, zorder=0)
    ax.axvline(0, color="#c9c8c3", lw=0.8, zorder=0)
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
    ax.set_title(title)
    _clean_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_loadings(loadings, path, title, n_pc=4):
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
    L = loadings.iloc[:, :n_pc]
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(L) + 1.5))
    im = ax.imshow(L.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n_pc), L.columns)
    ax.set_yticks(range(len(L)), L.index)
    for i in range(L.shape[0]):
        for j in range(n_pc):
            ax.text(j, i, f"{L.values[i, j]:.2f}", ha="center", va="center", fontsize=9, color="#0b0b0b")
    ax.set_xticks(np.arange(-0.5, n_pc), minor=True)
    ax.set_yticks(np.arange(-0.5, len(L)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- PCA
def run_pca(data: pd.DataFrame, label: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    X = StandardScaler().fit_transform(data[FEATURES])
    pca = PCA()
    pc = pca.fit_transform(X)
    pc_names = [f"PC{i}" for i in range(1, pc.shape[1] + 1)]
    evr = pca.explained_variance_ratio_

    variance = pd.DataFrame({"PC": pc_names, "特徵值": pca.explained_variance_,
                             "解釋變異比例": evr, "累積解釋變異比例": np.cumsum(evr)})
    loadings = pd.DataFrame(pca.components_.T * np.sqrt(pca.explained_variance_),
                            index=FEATURES, columns=pc_names)
    components = pd.DataFrame(pca.components_.T, index=FEATURES, columns=pc_names)
    scores = pd.concat([data[["編號", "七群分類"] + FEATURES].reset_index(drop=True),
                        pd.DataFrame(pc, columns=pc_names)], axis=1)
    order = TYPE_ORDER + [UNCLASSIFIED]
    cluster_pc = (scores.groupby("七群分類")[pc_names[:4]]
                  .agg(["mean", "std", "count"]).reindex(order).dropna(how="all"))
    cluster_feat = scores.groupby("七群分類")[FEATURES].mean().reindex(order).dropna(how="all")

    with pd.ExcelWriter(out_dir / "pca_result.xlsx") as w:
        variance.to_excel(w, sheet_name="解釋變異量", index=False)
        loadings.to_excel(w, sheet_name="Loadings(相關)")
        components.to_excel(w, sheet_name="特徵向量")
        data[FEATURES].corr().to_excel(w, sheet_name="變數相關矩陣")
        scores.to_excel(w, sheet_name="PC分數", index=False)
        cluster_pc.to_excel(w, sheet_name="各群PC平均")
        cluster_feat.to_excel(w, sheet_name="各群原始變數平均")

    plot_scree(evr, out_dir / "pca_scree.png", f"PCA 陡坡圖 — {label}（n={len(data)}）")
    plot_scores(scores, evr, out_dir / "pca_scores_PC1_PC2.png", f"PC1–PC2 分數 — {label}（依七群上色）")
    plot_loadings(loadings, out_dir / "pca_loadings_heatmap.png", f"Loadings — {label}")

    print(f"\n========== {label}  n={len(data)} ==========")
    print(variance.head(6).round(3).to_string(index=False))
    print("Loadings (PC1–PC4)：")
    print(loadings[pc_names[:4]].round(3))
    print("各群 PC 平均 (PC1–PC2)：")
    print(scores.groupby("七群分類")[pc_names[:2]].agg(["mean", "count"]).reindex(order).dropna(how="all").round(3))
    return {"n": len(data), "variance": variance, "loadings": loadings, "evr": evr}


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = base.load_data()
    data_all = df.dropna(subset=FEATURES + ["sex"])
    print(f"總筆數: {len(df)}，特徵與性別完整: {len(data_all)} 人")

    results = {}
    for key, (label, code) in SEXES.items():
        results[key] = run_pca(data_all[data_all["sex"] == code], label, OUT_DIR / key)

    # 兩性別比較表
    var_cmp = pd.concat({SEXES[k][0]: r["variance"].set_index("PC")[["特徵值", "解釋變異比例", "累積解釋變異比例"]]
                         for k, r in results.items()}, axis=1)
    load_cmp = pd.concat({SEXES[k][0]: r["loadings"].iloc[:, :4] for k, r in results.items()}, axis=1)
    with pd.ExcelWriter(OUT_DIR / "pca_sex_comparison.xlsx") as w:
        pd.DataFrame({"性別": [SEXES[k][0] for k in results], "n": [r["n"] for r in results.values()]}) \
            .to_excel(w, sheet_name="樣本數", index=False)
        var_cmp.to_excel(w, sheet_name="解釋變異量比較")
        load_cmp.to_excel(w, sheet_name="Loadings比較(PC1-4)")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, (k, r) in zip(axes, results.items()):
        draw_scree(ax, r["evr"], f"{SEXES[k][0]}（n={r['n']}）")
    fig.suptitle("PCA 陡坡圖：Male vs Female")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_scree_male_female.png", dpi=200)
    plt.close(fig)

    print(f"\n輸出資料夾: {OUT_DIR}")


if __name__ == "__main__":
    main()
