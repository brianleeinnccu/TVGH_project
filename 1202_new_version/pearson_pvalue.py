"""
Pearson 相關係數與 p-value（原資料集，不補值）。

資料：1202_new_version/dataset/智慧眼鏡總表-1151006_更新版.xlsx（唯讀，不修改原檔）
變數（21 個，括號為原欄）：
  性別 G（男=1、女=0）、年紀 H、教育程度 I（換算教育年數）、BMI O、校正後最大握力 P、
  測驗時MMSE R、MoCA S、BSRS T、GDS U、總分 BG、眼動 BL~BS（含眨眼 BM）、
  IPAQ_TOTAL MET CP、椅子起站五次時間 EA、SPPB總分 EB

缺值判定（測驗為 0 保留，只有真的沒資料或確定錯誤才算缺值；判定後維持空白，不補值）：
  空白或文字；握力 = 0；眼動固視時間與固視點皆 0（8 個眼動變數）；IPAQ = 0 且 IPAQ_分級空白；
  椅子起站 = 0；BMI < 12 或 > 60（BMI 與握力）；注視% > 1.01；閱讀時間 < 固視時間
只保留有編號的受試者列。

統計：每一對變數用兩者都有值的人（成對刪除），scipy.stats.pearsonr 計算 r 與雙尾 p-value；
另附 Benjamini–Hochberg 校正（FDR）後的 q 值。

輸出：1202_new_version/Pearson/
  pearson_pvalue.xlsx：說明、r(含星號)、r、p-value、樣本數、所有變數對（長表）、各變數有效人數
  pearson_heatmap.png：r 值熱圖（下三角，每格顯示 r、星號與 p-value，|r| ≥ 0.7 粗體）
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from openpyxl.utils import column_index_from_string as col_idx
from scipy import stats

HERE = Path(__file__).resolve().parent
SRC = HERE / "dataset" / "智慧眼鏡總表-1151006_更新版.xlsx"
OUT_DIR = HERE / "Pearson"
COLS = {"G": "性別(男=1)", "H": "年紀", "I": "教育年數", "O": "BMI", "P": "校正後最大握力",
        "R": "MMSE", "S": "MoCA", "T": "BSRS", "U": "GDS", "BG": "總分",
        "BL": "注視時間百分比", "BM": "眨眼次數", "BN": "總體閱讀時間", "BO": "總體固視時間",
        "BP": "平均固視時間", "BQ": "固視點數量", "BR": "長固視點300-1000ms", "BS": "長固視點1000ms以上",
        "CP": "IPAQ_MET", "EA": "椅子起站五次時間", "EB": "SPPB"}
EYE = ["BL", "BM", "BN", "BO", "BP", "BQ", "BR", "BS"]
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

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def load_raw():
    raw = pd.read_excel(SRC, header=None)        # 只讀取
    df = raw.iloc[1:].copy()
    df.index = df.index + 1                      # = Excel 列號
    col = lambda c: df[col_idx(c) - 1]
    num = {c: pd.to_numeric(col(c), errors="coerce") for c in COLS if c not in ("G", "I")}
    num["G"] = col("G").map({"男": 1, "女": 0})
    num["I"] = col("I").map(EDU_YEARS)

    def to_missing(cols, mask):
        for c in cols:
            num[c] = num[c].mask(mask.fillna(False))

    bo, bq, bn = num["BO"].copy(), num["BQ"].copy(), num["BN"].copy()
    to_missing(["P"], num["P"] == 0)
    to_missing(EYE, (bo == 0) & (bq == 0))
    to_missing(["CP"], (num["CP"] == 0) & col("CQ").isna())
    to_missing(["EA"], num["EA"] == 0)
    to_missing(["O", "P"], (num["O"] < 12) | (num["O"] > 60))
    to_missing(["BL"], num["BL"] > 1.01)
    to_missing(["BN"], bn < bo)

    out = pd.DataFrame({name: num[c] for c, name in COLS.items()})
    return out[col("A").notna()].reset_index(drop=True)


def bh_fdr(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    tmp = np.empty_like(pv)
    tmp[order] = ranked
    q[ok] = tmp
    return q


def stars(p):
    return "" if np.isnan(p) else "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def fmt_p(p):
    if np.isnan(p):
        return ""
    return "p<.001" if p < .001 else f"p={p:.3f}".replace("0.", ".", 1)


def heatmap(corr, pvals, path, title):
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.9 * n + 3, 0.8 * n + 1.8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    im = ax.imshow(np.ma.array(corr.values, mask=mask), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), corr.index)
    for i in range(n):
        for j in range(i + 1):
            v = corr.values[i, j]
            if np.isnan(v):
                continue
            color = "white" if abs(v) >= 0.75 and i != j else "#0b0b0b"
            if i == j:
                ax.text(j, i, "1", ha="center", va="center", fontsize=9, color=color)
                continue
            p = pvals.values[i, j]
            ax.text(j, i - 0.13, f"{v:.2f}{stars(p)}", ha="center", va="center", fontsize=8.5,
                    fontweight="bold" if abs(v) >= 0.7 else "normal", color=color)
            ax.text(j, i + 0.2, fmt_p(p), ha="center", va="center", fontsize=6.5, color=color)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    d = load_raw()
    names = list(d.columns)
    k = len(names)
    R = pd.DataFrame(np.eye(k), index=names, columns=names)
    P = pd.DataFrame(0.0, index=names, columns=names)
    N = pd.DataFrame(0, index=names, columns=names)
    rows = []
    for i, a in enumerate(names):
        N.loc[a, a] = int(d[a].notna().sum())
        for b in names[i + 1:]:
            pair = d[[a, b]].dropna()
            n = len(pair)
            if n >= 3 and pair[a].nunique() > 1 and pair[b].nunique() > 1:
                r, p = stats.pearsonr(pair[a], pair[b])
            else:
                r, p = np.nan, np.nan
            R.loc[a, b] = R.loc[b, a] = r
            P.loc[a, b] = P.loc[b, a] = p
            N.loc[a, b] = N.loc[b, a] = n
            rows.append({"變數A": a, "變數B": b, "r": r, "p-value": p, "樣本數": n})

    long = pd.DataFrame(rows)
    long["q-value(FDR)"] = bh_fdr(long["p-value"])
    long["顯著(p<.05)"] = np.where(long["p-value"] < .05, "是", "否")
    long["FDR後顯著(q<.05)"] = np.where(long["q-value(FDR)"] < .05, "是", "否")
    long = long.sort_values("p-value")
    R_star = R.round(3).astype(str).replace("nan", "") + P.map(stars)
    for a in names:
        R_star.loc[a, a] = "1"
    valid = d.notna().sum().rename("有效人數").to_frame()
    valid["缺值%"] = (100 - valid["有效人數"] / len(d) * 100).round(1)

    heatmap(R, P, OUT_DIR / "pearson_heatmap.png",
            "Pearson 相關與 p-value（原資料集，未補值，成對刪除；* p<.05、** p<.01、*** p<.001，未校正）")
    note = pd.DataFrame({"說明": [
        f"來源：{SRC.name}（唯讀，未修改）；受試者 {len(d)} 人（有編號的列）",
        "未補值：判定為缺值的格子維持空白，每一對變數只用兩者都有值的人（成對刪除）",
        "缺值判定：空白或文字；握力 = 0；眼動固視時間與固視點皆 0；IPAQ = 0 且未填問卷；椅子起站 = 0；"
        "BMI < 12 或 > 60（BMI 與握力）；注視% > 1.01；閱讀時間 < 固視時間",
        "p-value：Pearson 相關的雙尾檢定（H0: r = 0）",
        f"q-value：Benjamini–Hochberg 多重比較校正，共 {long['p-value'].notna().sum()} 對",
        "星號：* p<.05、** p<.01、*** p<.001（未校正）",
        f"SPPB 只有 {int(d['SPPB'].notna().sum())} 筆有效值，相關與 p-value 僅供參考；樣本數 < 3 的對無法計算（空白）",
        "總體閱讀時間含 TC-R151 的 13276 秒（原資料值，未排除），會影響閱讀時間相關的 r",
        "樣本數大時，很小的 r 也會顯著：請同時看 r 的大小，不要只看 p-value",
    ]})
    with pd.ExcelWriter(OUT_DIR / "pearson_pvalue.xlsx") as w:
        note.to_excel(w, sheet_name="說明", index=False)
        R_star.to_excel(w, sheet_name="r(含星號)")
        R.round(3).to_excel(w, sheet_name="r")
        P.map(lambda x: np.nan if np.isnan(x) else float(f"{x:.3g}")).to_excel(w, sheet_name="p-value")
        N.to_excel(w, sheet_name="樣本數")
        long.round({"r": 3}).to_excel(w, sheet_name="所有變數對", index=False)
        valid.to_excel(w, sheet_name="各變數有效人數")
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            for cells in ws.columns:
                ws.column_dimensions[cells[0].column_letter].width = min(
                    max(9, max(len(str(c.value or "")) for c in cells) * 1.6), 60)

    pd.set_option("display.width", 250)
    print(f"受試者 {len(d)} 人；有效值：")
    print(valid.T.to_string())
    print(f"\n顯著 p<.05：{(long['p-value'] < .05).sum()} / {long['p-value'].notna().sum()} 對；"
          f"FDR q<.05：{(long['q-value(FDR)'] < .05).sum()} 對")
    show = long[long["r"].abs() >= 0.3].copy()
    show["p-value"] = show["p-value"].map(lambda x: f"{x:.2e}")
    show["q-value(FDR)"] = show["q-value(FDR)"].map(lambda x: f"{x:.2e}")
    print("\n|r| ≥ 0.3 的變數對：")
    print(show.sort_values("r", key=abs, ascending=False).round(3).to_string(index=False))
    print("\nMMSE / MoCA：")
    mm = long[long["變數A"].isin(["MMSE", "MoCA"]) | long["變數B"].isin(["MMSE", "MoCA"])]
    print(mm.sort_values("r", key=abs, ascending=False).round(3).to_string(index=False))
    print(f"\n輸出: {OUT_DIR}")


if __name__ == "__main__":
    main()
