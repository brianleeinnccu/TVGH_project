"""
抓出 |r| ≥ 0.8 的高度相關（高度共線性）變數對，並畫散布圖。

資料與缺值判定同 pearson_pvalue.py（原資料集，不補值，成對刪除）。
輸出：1202_new_version/Pearson/high_corr_0.8/
  高相關變數對_r0.8.xlsx：變數對清單（r、p、q、樣本數）＋每對的原始資料
  散布圖_r0.8.png：所有變數對的散布圖（含迴歸線、r、p、n）
  高相關熱圖_r0.8.png：涉及的變數彼此的相關熱圖
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from pearson_pvalue import OUT_DIR as PEARSON_DIR, bh_fdr, fmt_p, heatmap, load_raw

THRESHOLD = 0.8
OUT_DIR = PEARSON_DIR / "high_corr_0.8"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = load_raw()
    names = list(d.columns)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pair = d[[a, b]].dropna()
            if len(pair) >= 3 and pair[a].nunique() > 1 and pair[b].nunique() > 1:
                r, p = stats.pearsonr(pair[a], pair[b])
                rows.append({"變數A": a, "變數B": b, "r": r, "p-value": p, "樣本數": len(pair)})
    allp = pd.DataFrame(rows)
    allp["q-value(FDR)"] = bh_fdr(allp["p-value"])
    hi = allp[allp["r"].abs() >= THRESHOLD].sort_values("r", key=abs, ascending=False).reset_index(drop=True)
    hi["備註"] = np.where(hi["樣本數"] < 30, f"樣本數過少，僅供參考", "")

    # 散布圖
    n = len(hi)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.6 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, (_, row) in zip(axes, hi.iterrows()):
        a, b = row["變數A"], row["變數B"]
        pair = d[[a, b]].dropna()
        ax.scatter(pair[a], pair[b], s=14 if len(pair) > 50 else 40, alpha=0.45 if len(pair) > 50 else 0.85,
                   color="#2a78d6", edgecolors="white", linewidths=0.4)
        slope, inter = np.polyfit(pair[a], pair[b], 1)
        xs = np.linspace(pair[a].min(), pair[a].max(), 50)
        ax.plot(xs, slope * xs + inter, color="#eb6834", lw=2)
        ax.set_xlabel(a)
        ax.set_ylabel(b)
        warn = "\n（樣本數過少，僅供參考）" if row["樣本數"] < 30 else ""
        ax.set_title(f"r = {row['r']:.3f}，{fmt_p(row['p-value'])}，n = {row['樣本數']}{warn}", fontsize=11)
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"|r| ≥ {THRESHOLD} 的變數對（原資料集，未補值，成對刪除）", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "散布圖_r0.8.png", dpi=200)
    plt.close(fig)

    # 涉及變數的小熱圖
    vars_ = list(dict.fromkeys(list(hi["變數A"]) + list(hi["變數B"])))
    vars_ = [v for v in names if v in vars_]
    sub = d[vars_]
    R = sub.corr()
    P = pd.DataFrame(np.nan, index=vars_, columns=vars_)
    for x in vars_:
        for y in vars_:
            if x != y:
                pr = sub[[x, y]].dropna()
                if len(pr) >= 3 and pr[x].nunique() > 1 and pr[y].nunique() > 1:
                    P.loc[x, y] = stats.pearsonr(pr[x], pr[y])[1]
    heatmap(R, P, OUT_DIR / "高相關熱圖_r0.8.png", f"涉及 |r| ≥ {THRESHOLD} 的變數之間的相關")

    with pd.ExcelWriter(OUT_DIR / "高相關變數對_r0.8.xlsx") as w:
        out = hi.copy()
        out["r"] = out["r"].round(3)
        out.to_excel(w, sheet_name="高相關變數對", index=False)
        for k, row in hi.iterrows():
            d[[row["變數A"], row["變數B"]]].dropna().to_excel(w, sheet_name=f"資料{k + 1}", index=False)
        for ws in w.book.worksheets:
            for cells in ws.columns:
                ws.column_dimensions[cells[0].column_letter].width = min(
                    max(9, max(len(str(c.value or "")) for c in cells) * 1.6), 40)

    pd.set_option("display.width", 200)
    print(hi.round(4).to_string(index=False))
    print(f"輸出: {OUT_DIR}")


if __name__ == "__main__":
    main()
