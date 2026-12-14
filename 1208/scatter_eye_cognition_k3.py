"""
K-means（PC1、PC2）k = 3：ReadEye 8 個眼動變數 vs 六面向認知總分 散布圖，依群上色。

資料：1202_new_version/dataset/智慧眼鏡總表-1151006_更新版.xlsx（經 pearson_pvalue.load_raw，原始有效值，不含補值）
群別：1202_new_version/KMeans_PC1PC2/kmeans_result.xlsx 的「各人群別」k3_群別
每張圖只畫該眼動變數與認知總分都有有效值的人。
x 軸上限：總體閱讀時間固定 250 秒；其他變數若最大值遠大於第 99.5 百分位，截到約第 99.5 百分位，
  超出者畫在右邊界並列在圖上（不刪除，只是不在畫面內）
相關：Spearman（不受極端值影響），整體與各群分別計算
輸出：1208/散布圖_眼動vs認知總分_k3/
  散布圖_{變數}_認知總分_k3.png（8 張）、散布圖_總覽_k3.png（2×4 合併）、散布圖_眼動vs認知總分_k3.xlsx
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
OUT_DIR = HERE / "散布圖_眼動vs認知總分_k3"
SRC_DIR = HERE.parent / "1202_new_version"
sys.path.insert(0, str(SRC_DIR))
from pearson_pvalue import load_raw  # noqa: E402

ASSIGN_FILE = SRC_DIR / "KMeans_PC1PC2" / "kmeans_result.xlsx"
GROUPS = ["群1", "群2", "群3"]
NAMES = {"群1": "一般", "群2": "情緒困擾", "群3": "眼動負擔高"}
COLORS = {"群1": "#2a78d6", "群2": "#eb6834", "群3": "#1f9e74"}
Y = "總分"
VARS = [("注視時間百分比", "注視時間百分比（0–1）", None), ("眨眼次數", "眨眼次數（次）", "auto"),
        ("總體閱讀時間", "總體閱讀時間（秒）", 250), ("總體固視時間", "總體固視時間（秒）＊", "auto"),
        ("平均固視時間", "平均固視時間（秒）", "auto"), ("固視點數量", "固視點數量（個）", "auto"),
        ("長固視點300-1000ms", "長固視點 300–1000 ms（個）＊", "auto"),
        ("長固視點1000ms以上", "長固視點 ≥ 1000 ms（個）", "auto")]
STAR = "＊ = 因高度共線性（|r| ≥ 0.8）未納入 18 特徵 PCA"

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def fmt_p(p):
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".", 1)


def x_limit(x, rule):
    if rule is None:
        return None
    if rule != "auto":
        return float(rule)
    q = x.quantile(0.995)
    if x.max() <= q * 1.5:
        return None
    mag = 10 ** np.floor(np.log10(q))
    return float(np.ceil(q / mag * 2) / 2 * mag)       # 往上取到好讀的數字


def panel(ax, d, x, xlabel, cap, small=False):
    """畫一個散布圖；回傳各群與全部的相關結果、超出畫面的人"""
    res = []
    xs = d[x] if cap is None else d[x].clip(upper=cap)
    for g in GROUPS:
        m = d["群"] == g
        s = d[m]
        rho, p = stats.spearmanr(s[x], s[Y])
        res.append({"變數": x, "群": f"{g} {NAMES[g]}", "n": len(s), f"{x}中位數": None,
                    "眼動中位數": round(s[x].median(), 3), "認知總分中位數": round(s[Y].median(), 1),
                    "Spearman ρ": round(rho, 3), "p": float(f"{p:.3g}")})
        ax.scatter(xs[m], s[Y], s=8 if small else 18, alpha=0.55 if small else 0.6, color=COLORS[g],
                   edgecolors="white", linewidths=0.3 if small else 0.4, zorder=3,
                   label=f"{g} {NAMES[g]}（n={len(s)}）  ρ = {rho:.2f}，{fmt_p(p)}")
        ax.scatter(s[x].median(), s[Y].median(), s=110 if small else 190, marker="X", color=COLORS[g],
                   edgecolors="black", linewidths=1, zorder=5)
    rho, p = stats.spearmanr(d[x], d[Y])
    res.append({"變數": x, "群": "全部", "n": len(d), "眼動中位數": round(d[x].median(), 3),
                "認知總分中位數": round(d[Y].median(), 1), "Spearman ρ": round(rho, 3), "p": float(f"{p:.3g}")})
    for r in res:
        r.pop(f"{x}中位數", None)
    out = d[d[x] > cap].sort_values(x) if cap is not None else d.iloc[0:0]
    if cap is not None:
        lo = min(0, d[x].min())
        ax.set_xlim(lo - cap * 0.02, cap * 1.02)       # 左右各留 2%，避免落在 0 的點被切掉
    ax.set_xlabel(xlabel, fontsize=9 if small else 10)
    ax.set_ylabel("六面向認知總分（0–100）", fontsize=9 if small else 10)
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return res, out, rho, p


def main():
    OUT_DIR.mkdir(exist_ok=True)
    assign = pd.read_excel(ASSIGN_FILE, sheet_name="各人群別")
    real = load_raw()
    assert len(real) == len(assign), "人數與群別表不一致"

    all_rows, all_out, points = [], [], {}
    fig_all, axes = plt.subplots(2, 4, figsize=(22, 10.5))
    for (x, title, rule), ax_all in zip(VARS, axes.flat):
        d = pd.DataFrame({"編號": assign["編號"], "群": assign["k3_群別"], x: real[x], Y: real[Y]}).dropna()
        cap = x_limit(d[x], rule)
        points[x] = d

        # 單張
        fig, ax = plt.subplots(figsize=(10, 7))
        res, out, rho, p = panel(ax, d, x, title, cap)
        if len(out):
            show = out if len(out) <= 6 else out.tail(6)
            txt = f"超出畫面 {len(out)} 人（畫在右邊界）" + ("，列出最大 6 位" if len(out) > 6 else "") + "：\n" + \
                  "\n".join(f"{r['編號']}：{r[x]:,.4g}，總分 {r[Y]:.1f}（{r['群']}）" for _, r in show.iterrows())
            ax.text(0.98, 0.03, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="#3a3a3a",
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#d0d0d0"), zorder=6)
        ax.set_title(f"K-means（PC1、PC2）k = 3：{title} vs 認知總分（n = {len(d)}）\n"
                     f"X = 各群中位數；全部 Spearman ρ = {rho:.2f}，{fmt_p(p)}；原始有效值，不含補值"
                     + (f"\n{STAR}" if "＊" in title else ""), fontsize=11)
        ax.legend(frameon=False, loc="upper right", fontsize=9.5, markerscale=1.5)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"散布圖_{x}_認知總分_k3.png", dpi=200)
        plt.close(fig)

        # 總覽
        panel(ax_all, d, x, title, cap, small=True)
        ax_all.set_title(f"{title}\n全部 ρ = {rho:.2f}，{fmt_p(p)}（n = {len(d)}）"
                         + (f"；{len(out)} 人超出畫面" if len(out) else ""), fontsize=10.5)

        all_rows += res
        for _, r in out.iterrows():
            all_out.append({"變數": x, "編號": r["編號"], "群": r["群"], "值": r[x], "認知總分": r[Y], "畫面上限": cap})

    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[g], markersize=8, label=f"{g} {NAMES[g]}")
               for g in GROUPS]
    handles.append(plt.Line2D([], [], marker="X", ls="", color="#6b6b6b", markeredgecolor="black", markersize=10,
                              label="各群中位數"))
    fig_all.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.955),
                   fontsize=11)
    fig_all.suptitle("K-means（PC1、PC2）k = 3：ReadEye 眼動變數 vs 六面向認知總分（Spearman ρ；原始有效值，不含補值）\n"
                     f"{STAR}", fontsize=13, y=0.995)
    fig_all.tight_layout(rect=(0, 0, 1, 0.93))
    fig_all.savefig(OUT_DIR / "散布圖_總覽_k3.png", dpi=200)
    plt.close(fig_all)

    t = pd.DataFrame(all_rows)
    wide = t.pivot_table(index="變數", columns="群", values="Spearman ρ", sort=False)
    wide = wide[[f"{g} {NAMES[g]}" for g in GROUPS] + ["全部"]]
    note = pd.DataFrame({"說明": [
        "資料：1202_new_version/dataset/智慧眼鏡總表-1151006_更新版.xlsx，原始有效值（不含補值），缺值判定同 pearson_pvalue.py",
        "群別：1202_new_version/KMeans_PC1PC2/kmeans_result.xlsx 的 k3_群別",
        "每個變數只用該變數與認知總分都有值的人，因此 n 不同",
        "相關：Spearman ρ；圖中 X 為各群中位數",
        "x 軸上限：總體閱讀時間 250 秒；其他變數若最大值 > 1.5 × 第 99.5 百分位則截斷，超出者畫在右邊界，名單見「超出畫面」",
        "整體 ρ 包含群間差異；且眼動與認知總分是 PCA 輸入，群沿此方向排開部分來自分群方法本身",
        STAR,
    ]})
    with pd.ExcelWriter(OUT_DIR / "散布圖_眼動vs認知總分_k3.xlsx") as w:
        note.to_excel(w, sheet_name="說明", index=False)
        wide.reset_index().to_excel(w, sheet_name="Spearman總表", index=False)
        t.to_excel(w, sheet_name="各群摘要", index=False)
        pd.DataFrame(all_out).to_excel(w, sheet_name="超出畫面", index=False)
        for x, d in points.items():
            d.to_excel(w, sheet_name=f"資料_{x}"[:31], index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            for cells in ws.columns:
                width = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells[:300])
                ws.column_dimensions[cells[0].column_letter].width = min(max(8, width + 2), 90)

    pd.set_option("display.width", 250)
    print(wide.round(3).to_string())
    print(t[t["群"] == "全部"][["變數", "n", "Spearman ρ", "p"]].to_string(index=False))
    print(pd.DataFrame(all_out).groupby("變數").agg(人數=("編號", "size"), 上限=("畫面上限", "first")).to_string())


if __name__ == "__main__":
    main()
