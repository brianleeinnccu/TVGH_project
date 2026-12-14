"""
以 age、sex、education、cog-eye、read-eye 作為特徵實作 PCA（獨立程式，不依賴其他資料夾）。

資料集：../智慧眼鏡總表-1151006.xlsx

特徵（共 11 個，皆標準化後進 PCA）：
  age       : 年紀
  sex       : 性別（男=1，女=0）
  education : 教育程度 → 教育年數
  cog-eye   : 記憶力_總分、數字串_總分、反向數字串_總分、定向_總分、文字_總分、解謎_總分
  read-eye  : 總體閱讀時間(秒)、固視點數量

另依決策樹流程圖（<60 / 60-70 / 71-80 歲）為受試者標上七群類型，僅用於圖表上色與各群比較，
不作為 PCA 特徵。PCA 以「上述特徵皆不缺值」的受試者計算（complete case），
未能分群者（如 >80 歲）仍納入 PCA，於圖中標為「未分群」。

輸出（PCA_1122/pca_output_cog_read_eye/）：
  pca_result.xlsx           : 解釋變異量、loadings、特徵向量、PC 分數、各群平均
  pca_scree.png             : 陡坡圖
  pca_scores_PC1_PC2.png    : PC1-PC2 散佈圖（依七群上色）
  pca_loadings_heatmap.png  : PC1-PC4 loadings 熱圖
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

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "智慧眼鏡總表-1151006.xlsx"
OUT_DIR = BASE_DIR / "pca_output_cog_read_eye"

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------- 特徵定義
COG_EYE = {
    "記憶力_總分": "cog_記憶力",
    "數字串_總分": "cog_數字串",
    "反向數字串_總分": "cog_反向數字串",
    "定向_總分": "cog_定向",
    "文字_總分": "cog_文字",
    "解謎_總分": "cog_解謎",
}
READ_EYE = {
    "總體閱讀時間(秒)": "read_總體閱讀時間",
    "固視點數量": "read_固視點數量",
}
FEATURES = ["age", "sex", "education", *COG_EYE.values(), *READ_EYE.values()]

EDU_YEARS = {
    "不識字": 0, "未就學": 0, "未讀書": 0, "無": 0,
    "國小肄業": 3, "小學": 6, "國小": 6, "國小畢業": 6,
    "國中": 9, "國中畢業": 9, "初中": 9,
    "高中肄業": 10, "高中(職)肄業": 10, "高中（職）肄業": 10,
    "高中": 12, "高職": 12, "高中(職)畢業": 12, "高中（職）畢業": 12,
    "大專肄業": 13, "大學肄業": 14,
    "專科": 14, "大專": 14, "三專": 14, "五專": 14, "大專畢業": 14,
    "大學": 16, "大學畢業": 16,
    "碩士": 18, "研究所": 18, "研究所畢業": 18, "研究所（含以上）畢業": 18,
    "博士": 22,
}

# ---------------------------------------------------------------- 決策樹七群（僅供上色）
TYPE_ORDER = ["專注閱讀型", "高效靜態型", "動態提升型", "複合活動型",
              "靜態閱讀型", "數位使用型", "螢幕觀賞型"]
UNCLASSIFIED = "未分群"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
TEXT_SECONDARY = "#52514e"


def classify_tree(age, long_fix, fix_time, read_time):
    """依流程圖分類；缺值或 >80 歲回傳 None。"""
    if pd.isna(age) or age > 80:
        return None
    if age < 60:
        return None if pd.isna(long_fix) else ("專注閱讀型" if long_fix > 0.87 else "高效靜態型")
    if age <= 70:
        return None if pd.isna(fix_time) else ("動態提升型" if fix_time > 44.16 else "複合活動型")
    if pd.isna(long_fix):
        return None
    if long_fix <= 4.61:
        return "螢幕觀賞型"
    if pd.isna(read_time):
        return None
    return "靜態閱讀型" if read_time > 127.66 else "數位使用型"


# ---------------------------------------------------------------- 讀資料
def load_data() -> pd.DataFrame:
    raw = pd.read_excel(DATA_PATH)
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")  # 「無資料」等文字 → NaN

    df = pd.DataFrame({
        "編號": raw["編號"],
        "age": num("年紀"),
        "sex": raw["性別"].map({"男": 1, "女": 0}),
        "education": raw["教育程度"].map(EDU_YEARS),
    })
    for src, name in {**COG_EYE, **READ_EYE}.items():
        df[name] = num(src)

    long_fix = num("較長固視點數量 ( 1000 ms以上 )")
    fix_time = num("總體固視時間(秒)")
    df["七群分類"] = [classify_tree(a, l, f, r) for a, l, f, r
                     in zip(df["age"], long_fix, fix_time, df["read_總體閱讀時間"])]
    df["七群分類"] = df["七群分類"].fillna(UNCLASSIFIED)

    unmapped = raw.loc[raw["教育程度"].notna() & df["education"].isna(), "教育程度"].unique()
    if len(unmapped):
        print(f"[注意] 未對應到教育年數的教育程度: {list(unmapped)}")
    return df


# ---------------------------------------------------------------- 圖表
def _clean_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_scree(evr: np.ndarray, path: Path) -> None:
    pcs = np.arange(1, len(evr) + 1)
    cum = np.cumsum(evr) * 100
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(pcs, evr * 100, color=COLORS[0], width=0.6, label="各 PC 解釋變異 (%)")
    ax.plot(pcs, cum, color=COLORS[1], marker="o", lw=2, ms=6, label="累積解釋變異 (%)")
    for x, y in zip(pcs[:4], cum[:4]):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=9, color=TEXT_SECONDARY)
    ax.set_xticks(pcs, [f"PC{i}" for i in pcs])
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.set_title("PCA 陡坡圖")
    ax.grid(axis="y", color="#e5e4e0", lw=0.8)
    ax.set_axisbelow(True)
    _clean_axes(ax)
    ax.legend(frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_scores(scores: pd.DataFrame, evr: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6.5))
    other = scores[scores["七群分類"] == UNCLASSIFIED]
    if len(other):
        ax.scatter(other["PC1"], other["PC2"], s=18, color="#bdbcb6", marker="o", alpha=0.6,
                   linewidths=0, label=f"{UNCLASSIFIED} (n={len(other)})")
    for t, c, m in zip(TYPE_ORDER, COLORS, MARKERS):
        sub = scores[scores["七群分類"] == t]
        if sub.empty:
            continue
        ax.scatter(sub["PC1"], sub["PC2"], s=28, color=c, marker=m, alpha=0.8,
                   edgecolors="white", linewidths=0.6, label=f"{t} (n={len(sub)})")
    ax.axhline(0, color="#c9c8c3", lw=0.8, zorder=0)
    ax.axvline(0, color="#c9c8c3", lw=0.8, zorder=0)
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
    ax.set_title("PC1–PC2 分數（依七群上色）")
    _clean_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_loadings(loadings: pd.DataFrame, path: Path, n_pc: int = 4) -> None:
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
    ax.set_title("Loadings（變數與 PC 的相關）")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 主程式
def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = load_data()

    data = df.dropna(subset=FEATURES).reset_index(drop=True)
    missing = df[FEATURES].isna().sum()
    print(f"總筆數: {len(df)}，特徵完整納入 PCA: {len(data)} 人")
    print("各特徵缺值數：")
    print(missing[missing > 0].to_string())

    X = StandardScaler().fit_transform(data[FEATURES])
    pca = PCA()
    pc_scores = pca.fit_transform(X)
    pc_names = [f"PC{i}" for i in range(1, pc_scores.shape[1] + 1)]
    evr = pca.explained_variance_ratio_

    variance = pd.DataFrame({
        "PC": pc_names,
        "特徵值": pca.explained_variance_,
        "解釋變異比例": evr,
        "累積解釋變異比例": np.cumsum(evr),
    })
    # loadings = 特徵向量 × sqrt(特徵值)，即標準化變數與 PC 的相關
    loadings = pd.DataFrame(pca.components_.T * np.sqrt(pca.explained_variance_),
                            index=FEATURES, columns=pc_names)
    components = pd.DataFrame(pca.components_.T, index=FEATURES, columns=pc_names)

    scores = pd.concat([data[["編號", "七群分類"] + FEATURES],
                        pd.DataFrame(pc_scores, columns=pc_names)], axis=1)
    order = TYPE_ORDER + [UNCLASSIFIED]
    cluster_pc = (scores.groupby("七群分類")[pc_names[:4]]
                  .agg(["mean", "std", "count"]).reindex(order).dropna(how="all"))
    cluster_feat = scores.groupby("七群分類")[FEATURES].mean().reindex(order).dropna(how="all")

    with pd.ExcelWriter(OUT_DIR / "pca_result.xlsx") as w:
        variance.to_excel(w, sheet_name="解釋變異量", index=False)
        loadings.to_excel(w, sheet_name="Loadings(相關)")
        components.to_excel(w, sheet_name="特徵向量")
        data[FEATURES].corr().to_excel(w, sheet_name="變數相關矩陣")
        scores.to_excel(w, sheet_name="PC分數", index=False)
        cluster_pc.to_excel(w, sheet_name="各群PC平均")
        cluster_feat.to_excel(w, sheet_name="各群原始變數平均")

    plot_scree(evr, OUT_DIR / "pca_scree.png")
    plot_scores(scores, evr, OUT_DIR / "pca_scores_PC1_PC2.png")
    plot_loadings(loadings, OUT_DIR / "pca_loadings_heatmap.png")

    pd.set_option("display.width", 200)
    print("\n解釋變異量：")
    print(variance.round(3).to_string(index=False))
    print("\nLoadings (PC1–PC4)：")
    print(loadings[pc_names[:4]].round(3))
    print("\n各群 PC 平均 (PC1–PC4)：")
    print(scores.groupby("七群分類")[pc_names[:4]].mean().reindex(order).dropna(how="all").round(3))
    print(f"\n輸出資料夾: {OUT_DIR}")


if __name__ == "__main__":
    main()
