"""
標準化 + PCA（18 個特徵）。

資料：dataset/智慧眼鏡總表_18特徵_補值後.xlsx 的「補值後資料(分析用)」（由 impute_18.py 產生，唯讀）
對象：有編號的受試者 1000 人
特徵（18 個，即檔案中的全部特徵欄位）：
  人口學 性別(男=1)、年紀、教育年數；身體 BMI、校正後最大握力；認知 MMSE、MoCA、總分；情緒 BSRS、GDS；
  眼動 注視時間百分比、眨眼次數、總體閱讀時間、平均固視時間、固視點數量、長固視點1000ms以上；
  運動 IPAQ_MET、椅子起站五次時間
前處理：不取 log；z-score 標準化（平均 0、標準差 1）
保留 PC 數：Kaiser 準則（特徵值 > 1）
負荷量 = 成分係數 × √特徵值（= 標準化特徵與 PC 分數的相關）

輸出：1202_new_version/PCA/
  pca_result.xlsx：說明、解釋變異量、負荷量、成分係數、共同性、PC分數、標準化資料
  pca_scree.png、pca_loadings_heatmap.png、pca_scores_PC1_PC2.png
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

HERE = Path(__file__).resolve().parent
DATA = HERE / "dataset" / "智慧眼鏡總表_18特徵_補值後.xlsx"
OUT_DIR = HERE / "PCA"
ID_COLS = ["Excel列號", "編號"]

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#6b6b6b"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    df = pd.read_excel(DATA, sheet_name="補值後資料(分析用)")
    feats = [c for c in df.columns if c not in ID_COLS]
    X = df[feats].astype(float)
    assert X.notna().all().all(), "分析用資料仍有缺值"
    Z = StandardScaler().fit_transform(X)

    pca = PCA().fit(Z)
    eig = pca.explained_variance_
    ratio = pca.explained_variance_ratio_
    pcs = [f"PC{i + 1}" for i in range(len(feats))]
    n_pc = int((eig > 1).sum())
    keep = pcs[:n_pc]

    var = pd.DataFrame({"特徵值": eig.round(3), "解釋變異%": (ratio * 100).round(2),
                        "累積解釋變異%": (ratio.cumsum() * 100).round(2),
                        "Kaiser保留(>1)": np.where(eig > 1, "是", "")}, index=pcs)
    coef = pd.DataFrame(pca.components_.T, index=feats, columns=pcs)
    load = coef * np.sqrt(eig)
    comm = (load[keep] ** 2).sum(axis=1).rename(f"共同性(前{n_pc}個PC)").to_frame()
    comm["共同性%"] = (comm.iloc[:, 0] * 100).round(1)
    comm = comm.sort_values("共同性%", ascending=False)
    scores = pd.DataFrame(pca.transform(Z), columns=pcs)
    scores = pd.concat([df[ID_COLS], scores], axis=1)
    zdf = pd.concat([df[ID_COLS], pd.DataFrame(Z, columns=feats)], axis=1)

    # 每個保留的 PC：|負荷量| ≥ 0.4 的特徵
    top = []
    for p in keep:
        s = load[p][load[p].abs() >= 0.4].sort_values(key=abs, ascending=False)
        top.append({"PC": p, "解釋變異%": round(ratio[pcs.index(p)] * 100, 1),
                    "|負荷量| ≥ 0.4 的特徵": "、".join(f"{k} {v:+.2f}" for k, v in s.items())})
    top = pd.DataFrame(top)

    # 極端值檢查：|z| > 10
    ext = []
    for f in feats:
        zi = zdf[f]
        for i in zi.index[zi.abs() > 10]:
            ext.append({"編號": df.loc[i, "編號"], "特徵": f, "原值": X.loc[i, f], "z": round(zi[i], 1)})
    ext = pd.DataFrame(ext)

    # 圖 1：陡坡圖
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(1, len(eig) + 1)
    ax.bar(x, ratio * 100, color=[BLUE if e > 1 else "#b9cbe6" for e in eig], width=0.7)
    ax2 = ax.twinx()
    ax2.plot(x, ratio.cumsum() * 100, color=ORANGE, lw=2, marker="o", ms=5)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("累積解釋變異 %", color=ORANGE)
    for s in ("top",):
        ax2.spines[s].set_visible(False)
    for xi, e, r in zip(x, eig, ratio):
        ax.text(xi, r * 100 + 0.3, f"{e:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, pcs, rotation=45)
    ax.set_ylabel("解釋變異 %（柱上數字為特徵值）")
    style(ax)
    ax.set_title(f"陡坡圖：18 個特徵，特徵值 > 1 的 PC 有 {n_pc} 個（深藍）")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_scree.png", dpi=200)
    plt.close(fig)

    # 圖 2：負荷量熱圖（保留的 PC）
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#f0efec", ORANGE])
    L = load[keep]
    fig, ax = plt.subplots(figsize=(1.1 * n_pc + 4, 0.42 * len(feats) + 1.8))
    im = ax.imshow(L.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n_pc), [f"{p}\n({ratio[i] * 100:.1f}%)" for i, p in enumerate(keep)])
    ax.set_yticks(range(len(feats)), feats)
    for i in range(len(feats)):
        for j in range(n_pc):
            v = L.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    fontweight="bold" if abs(v) >= 0.4 else "normal",
                    color="white" if abs(v) >= 0.7 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("負荷量（|負荷量| ≥ 0.4 粗體）")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_loadings_heatmap.png", dpi=200)
    plt.close(fig)

    # 圖 3：PC1–PC2 分數散布圖
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.scatter(scores["PC1"], scores["PC2"], s=12, alpha=0.5, color=BLUE, edgecolors="white", linewidths=0.3)
    far = scores.assign(d=np.hypot(scores["PC1"], scores["PC2"])).nlargest(3, "d")
    for _, r in far.iterrows():
        ax.annotate(r["編號"], (r["PC1"], r["PC2"]), xytext=(5, 5), textcoords="offset points",
                    fontsize=8, color=MUTED)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_xlabel(f"PC1（{ratio[0] * 100:.1f}%）")
    ax.set_ylabel(f"PC2（{ratio[1] * 100:.1f}%）")
    style(ax)
    ax.set_title("PC 分數：PC1 vs PC2（標出離原點最遠的 3 人）")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_scores_PC1_PC2.png", dpi=200)
    plt.close(fig)

    note = pd.DataFrame({"說明": [
        f"資料：{DATA.name}「補值後資料(分析用)」（唯讀），{len(df)} 人，{len(feats)} 個特徵",
        "前處理：不取 log；z-score 標準化",
        f"Kaiser 準則（特徵值 > 1）保留 {n_pc} 個 PC，累積解釋 {ratio[:n_pc].sum() * 100:.1f}%",
        "負荷量 = 成分係數 × √特徵值，可解讀為特徵與 PC 的相關；共同性 = 保留 PC 負荷量平方和",
        "TC-R151 總體閱讀時間 13276 秒保留原值，z 分數極大，可能單獨主導某個 PC（見「極端值|z|>10」）",
        "PC 的正負號方向是任意的，解讀時看同一 PC 內特徵的相對正負",
    ]})
    with pd.ExcelWriter(OUT_DIR / "pca_result.xlsx") as w:
        note.to_excel(w, sheet_name="說明", index=False)
        var.to_excel(w, sheet_name="解釋變異量")
        top.to_excel(w, sheet_name="各PC主要特徵", index=False)
        load.round(3).to_excel(w, sheet_name="負荷量")
        coef.round(3).to_excel(w, sheet_name="成分係數")
        comm.round(3).to_excel(w, sheet_name="共同性")
        ext.to_excel(w, sheet_name="極端值|z|>10", index=False)
        scores.round(4).to_excel(w, sheet_name="PC分數", index=False)
        zdf.round(4).to_excel(w, sheet_name="標準化資料", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            for cells in ws.columns:
                width = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells[:300])
                ws.column_dimensions[cells[0].column_letter].width = min(max(8, width + 2), 90)

    pd.set_option("display.width", 250)
    print(var.head(n_pc + 2).to_string())
    print()
    print(top.to_string(index=False))
    print()
    print(comm.to_string())
    print()
    print(ext.to_string(index=False))
    print(f"輸出: {OUT_DIR}")


if __name__ == "__main__":
    main()
