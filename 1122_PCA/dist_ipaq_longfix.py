"""
IPAQ_TOTAL MET 與 較長固視點數量(300-1000ms) 的分佈。
資料集：兩個變數皆不缺值者；缺值判定沿用 pca_13features.load_data()
（IPAQ MET = 0 且未填問卷 → 缺值；總體固視時間 = 0 → 眼動缺值）。

輸出（PCA_1122/dist_ipaq_longfix/）：
  distribution.xlsx（描述統計、分組次數、資料）、hist_ipaq_longfix.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pca_13features as m13

OUT_DIR = m13.base.BASE_DIR / "dist_ipaq_longfix"
COLS = {"IPAQ_TOTAL MET": "IPAQ_MET", "較長固視點數量 ( 300-1000 ms )": "較長固視點300-1000ms"}
BLUE, INK, MUTED, SURFACE = "#2a78d6", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def load() -> pd.DataFrame:
    m13.FEATURE_SPEC = {k: (v, False) for k, v in COLS.items()} | {
        k: v for k, v in m13.FEATURE_SPEC.items() if k not in COLS}
    df = m13.load_data()
    raw = pd.read_excel(m13.base.DATA_PATH, usecols=["編號", "性別", "年紀", "IPAQ_分級"])
    df = pd.concat([raw, df[list(COLS.values())]], axis=1).dropna(subset=list(COLS.values()))
    df.insert(0, "Excel列號", df.index + 2)
    return df


def describe(s: pd.Series) -> dict:
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    iqr = q[0.75] - q[0.25]
    return {"n": len(s), "平均": s.mean(), "標準差": s.std(), "最小": s.min(), "P5": q[0.05], "Q1": q[0.25],
            "中位數": q[0.5], "Q3": q[0.75], "P95": q[0.95], "最大": s.max(), "偏態": s.skew(), "峰度": s.kurt(),
            "0 的筆數": int((s == 0).sum()), "> Q3+1.5IQR": int((s > q[0.75] + 1.5 * iqr).sum()),
            "> Q3+3IQR": int((s > q[0.75] + 3 * iqr).sum())}


def hist(ax, s, title, xlabel, bins, ids=None):
    counts, edges, _ = ax.hist(s, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=1.5)
    ymax = counts.max()
    ax.set_ylim(0, ymax * 1.12)
    # 每個極端值（> Q3 + 3×IQR）在 x 軸上畫一條刻線
    q1, q3 = s.quantile([0.25, 0.75])
    ext = s[s > q3 + 3 * (q3 - q1)]
    ax.plot(ext, np.full(len(ext), ymax * 0.03), "|", color=INK, markersize=9, markeredgewidth=1.2)
    if ids is not None:  # 標出最大值是誰
        i = s.idxmax()
        ax.annotate(f"最大值 {s[i]:,.0f}\n（{ids[i]}，Excel 列 {i + 2}）", xy=(s[i], ymax * 0.02),
                    xytext=(s[i], ymax * 0.35), ha="center", fontsize=8.5, color=INK,
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    med = s.median()
    ax.axvline(med, color=INK, linewidth=1, linestyle="--")
    ax.text(med, ax.get_ylim()[1] * 0.95, f" 中位數 {med:,.4g}", color=INK, fontsize=9, va="top")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel("人次", color=MUTED, fontsize=9)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c9c8c2")
    ax.tick_params(colors=MUTED, labelsize=8)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = load()
    met, lf = df["IPAQ_MET"], df["較長固視點300-1000ms"]
    stats = pd.DataFrame({
        "IPAQ_MET": describe(met), "log1p(IPAQ_MET)": describe(np.log1p(met)),
        "較長固視點300-1000ms": describe(lf), "log1p(較長固視點)": describe(np.log1p(lf)),
    })

    met_bins = [-0.1, 0, 600, 1500, 3000, 6000, 12000, 19278, np.inf]
    met_lab = ["0", "1–600", "601–1500", "1501–3000", "3001–6000", "6001–12000", "12001–19278", ">19278"]
    lf_bins = [-0.1, 0, 10, 20, 30, 40, 60, 100, np.inf]
    lf_lab = ["0", "1–10", "11–20", "21–30", "31–40", "41–60", "61–100", ">100"]
    freq = pd.concat({
        "IPAQ_MET": pd.cut(met, met_bins, labels=met_lab).value_counts(sort=False),
        "較長固視點": pd.cut(lf, lf_bins, labels=lf_lab).value_counts(sort=False),
    }, axis=1)
    freq_met = pd.cut(met, met_bins, labels=met_lab).value_counts(sort=False).rename_axis("MET 區間").reset_index(name="人次")
    freq_lf = pd.cut(lf, lf_bins, labels=lf_lab).value_counts(sort=False).rename_axis("較長固視點 區間").reset_index(name="人次")
    by_level = df.groupby("IPAQ_分級", dropna=False)["IPAQ_MET"].describe()

    with pd.ExcelWriter(OUT_DIR / "distribution.xlsx") as xw:
        stats.round(3).to_excel(xw, sheet_name="描述統計")
        freq_met.to_excel(xw, sheet_name="分組次數_MET", index=False)
        freq_lf.to_excel(xw, sheet_name="分組次數_較長固視點", index=False)
        by_level.round(1).to_excel(xw, sheet_name="MET依IPAQ分級")
        df.to_excel(xw, sheet_name="資料", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=SURFACE, layout="constrained")
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
    hist(axes[0, 0], met, "IPAQ_TOTAL MET（原始值）", "MET-min/週", 40, df["編號"])
    hist(axes[0, 1], np.log1p(met), "IPAQ_TOTAL MET（log1p）", "log1p(MET)", 30)
    hist(axes[1, 0], lf, "較長固視點數量 300–1000 ms（原始值）", "次數", 40, df["編號"])
    hist(axes[1, 1], np.log1p(lf), "較長固視點數量 300–1000 ms（log1p）", "log1p(次數)", 30)
    fig.suptitle(f"IPAQ_MET 與 較長固視點 皆有資料者的分佈（n = {len(df)}）", fontsize=13, color=INK)
    fig.savefig(OUT_DIR / "hist_ipaq_longfix.png", dpi=150, facecolor=SURFACE)

    pd.set_option("display.width", 200)
    print(stats.round(2).to_string())
    print(freq.to_string())
    print(by_level.round(0).to_string())
    print(f"輸出：{OUT_DIR}")


if __name__ == "__main__":
    main()
