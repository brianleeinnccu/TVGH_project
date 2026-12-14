"""
提取 18 個特徵並補值（原資料集只讀取、不修改）。

來源：dataset/智慧眼鏡總表-1151006_更新版.xlsx
特徵（18 個，依 |r| ≥ 0.8 篩選後保留，見 feature_select.py）：
  人口學 性別 G、年紀 H、教育程度 I；身體 BMI O、校正後最大握力 P；
  認知 MMSE R、MoCA S、總分 BG；情緒 BSRS T、GDS U；
  眼動 注視時間百分比 BL、眨眼次數 BM、總體閱讀時間 BN、平均固視時間 BP、固視點數量 BQ、長固視點1000ms以上 BS；
  運動 IPAQ_TOTAL MET CP、椅子起站五次時間 EA

缺值判定（同 pearson_pvalue.py；測驗為 0 保留，只有真的沒資料或確定錯誤才算缺值）：
  空白或文字；握力 = 0；眼動固視時間（BO）與固視點（BQ）皆 0 → 眼動變數皆缺值；
  IPAQ = 0 且 IPAQ_分級（CQ）空白；椅子起站 = 0；BMI < 12 或 > 60 → BMI 與握力缺值；
  注視% > 1.01；總體閱讀時間 < 總體固視時間（疑似單位為分鐘）
  ※ 判定眼動紀錄失敗與閱讀時間矛盾時會讀取 BO（總體固視時間），但 BO 不輸出
不額外設缺值：TC-R151 總體閱讀時間 13276 秒保留原值（極端值，未排除）

補值（統計量只用有效值計算）：
  連續數值欄位：中位數
  椅子起站    ：有效值中的最小值
  性別        ：眾數
  教育程度    ：原始文字的眾數（分析用欄位換算成對應教育年數）
只保留有編號的受試者列。

輸出：1202_new_version/dataset/智慧眼鏡總表_18特徵_補值後.xlsx
  補值後資料        ：編號 + 18 欄（原欄名；性別、教育程度為文字）
  補值後資料(分析用)：編號 + 18 欄（性別 男=1、教育年數；可直接做 PCA / 分群）
  補值標記          ：True = 該格為補值
  補值摘要、補值明細、說明
"""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import column_index_from_string as col_idx

from pearson_pvalue import EDU_YEARS

HERE = Path(__file__).resolve().parent
SRC = HERE / "dataset" / "智慧眼鏡總表-1151006_更新版.xlsx"
OUT_DIR = HERE / "dataset"
OUT = OUT_DIR / "智慧眼鏡總表_18特徵_補值後.xlsx"

FEATS = {"G": "性別(男=1)", "H": "年紀", "I": "教育年數", "O": "BMI", "P": "校正後最大握力",
         "R": "MMSE", "S": "MoCA", "BG": "總分", "T": "BSRS", "U": "GDS",
         "BL": "注視時間百分比", "BM": "眨眼次數", "BN": "總體閱讀時間", "BP": "平均固視時間",
         "BQ": "固視點數量", "BS": "長固視點1000ms以上", "CP": "IPAQ_MET", "EA": "椅子起站五次時間"}
EYE = ["BL", "BM", "BN", "BP", "BQ", "BS"]
MIN_IMPUTE = ["EA"]
EXTRA_MISSING = []      # 不額外設缺值（TC-R151 閱讀時間 13276 秒保留原值）


def main():
    OUT_DIR.mkdir(exist_ok=True)
    raw = pd.read_excel(SRC, header=None)            # 只讀取，不寫回
    header = raw.iloc[0]
    df = raw.iloc[1:].copy()
    df.index = df.index + 1                          # = Excel 列號
    df = df[df[0].notna()]                           # 只保留有編號的受試者
    col = lambda c: df[col_idx(c) - 1]
    ids = col("A")
    hname = lambda c: str(header[col_idx(c) - 1]).replace("\n", "")

    orig = {c: col(c) for c in FEATS}
    num = {c: pd.to_numeric(orig[c], errors="coerce") for c in FEATS if c not in ("G", "I")}
    num["G"] = orig["G"].map({"男": 1, "女": 0})
    num["I"] = orig["I"].map(EDU_YEARS)
    reason = {c: pd.Series("", index=df.index) for c in FEATS}
    for c in FEATS:
        reason[c] = reason[c].mask(orig[c].isna(), "空白")
        reason[c] = reason[c].mask(orig[c].notna() & num[c].isna(), "文字或無法辨識")

    def to_missing(cols, mask, why):
        mask = mask.fillna(False)
        for c in cols:
            hit = mask & num[c].notna()
            reason[c] = reason[c].mask(hit, why)
            num[c] = num[c].mask(hit)

    bo = pd.to_numeric(col("BO"), errors="coerce")
    bq, bn = num["BQ"].copy(), num["BN"].copy()
    to_missing(["P"], num["P"] == 0, "握力 = 0（未測量）")
    to_missing(EYE, (bo == 0) & (bq == 0), "眼動紀錄失敗（固視時間與固視點皆 0）")
    to_missing(["CP"], (num["CP"] == 0) & col("CQ").isna(), "IPAQ = 0 且未填問卷")
    to_missing(["EA"], num["EA"] == 0, "椅子起站 = 0（未測）")
    to_missing(["O", "P"], (num["O"] < 12) | (num["O"] > 60), "BMI < 12 或 > 60（身高輸入錯誤）")
    to_missing(["BL"], num["BL"] > 1.01, "注視時間百分比 > 1")
    to_missing(["BN"], bn < bo, "閱讀時間 < 固視時間（疑似單位為分鐘）")
    for c, sid, val, why in EXTRA_MISSING:
        hit = (ids == sid) & (num[c] == val)
        assert hit.sum() == 1, f"EXTRA_MISSING 找不到唯一一筆：{sid} {c}={val}"
        to_missing([c], hit, why)

    shown_df = pd.DataFrame({"Excel列號": df.index, "編號": ids.values}, index=df.index)
    ana_df = shown_df.copy()
    flag = pd.DataFrame({"編號": ids.values}, index=df.index)
    summary, detail = [], []
    for c, short in FEATS.items():
        name = hname(c)
        valid = num[c].dropna()
        miss = num[c].isna()
        if c == "G":
            fill = int(valid.mode().iloc[0])
            how, shown = "眾數", {1: "男", 0: "女"}[fill]
            ana = num[c].fillna(fill)
            out = ana.map({1: "男", 0: "女"})
        elif c == "I":
            txt = orig[c][num[c].notna()]            # 有效值的原始文字
            shown = txt.mode().iloc[0]
            fill = EDU_YEARS[shown]                  # 分析用：對應教育年數
            how = f"教育程度文字眾數（「{shown}」{int((txt == shown).sum())} 人；分析用 = {fill} 年）"
            ana = num[c].fillna(fill)
            out = orig[c].where(~miss, shown)        # 有效值保留原文字
        else:
            fill = float(valid.min() if c in MIN_IMPUTE else valid.median())
            how = "最小值" if c in MIN_IMPUTE else "中位數"
            shown = fill
            ana = num[c].fillna(fill)
            out = ana
        shown_df[name] = out
        ana_df[short] = ana
        flag[short] = miss
        summary.append({"原欄": c, "原欄名": name, "分析用欄名": short, "有效值": len(valid),
                        "缺值(補值筆數)": int(miss.sum()), "缺值%": round(miss.mean() * 100, 1),
                        "補值方式": how, "補入值": shown})
        for i in df.index[miss]:
            detail.append({"Excel列號": i, "編號": ids[i], "原欄": c, "欄名": name,
                           "原值": orig[c][i], "補入值": shown, "原因": reason[c][i]})

    summary = pd.DataFrame(summary)
    detail = pd.DataFrame(detail)
    note = pd.DataFrame({"說明": [
        f"來源：{SRC.name}（唯讀，未修改）；受試者 {len(df)} 人（有編號的列），18 個特徵",
        "特徵依 |r| ≥ 0.8 篩選：刪除總體固視時間、長固視點300-1000ms、SPPB（見 Pearson/特徵篩選_r0.8.xlsx）",
        "補值：連續數值欄位用中位數；椅子起站用最小值；性別用眾數；教育程度用原始文字的眾數（分析用欄位為對應的教育年數）",
        "中位數／最小值只用有效值計算：判定為缺值的值（0 代表未測、紀錄失敗或確定錯誤）不列入",
        "缺值判定：空白或文字；握力 = 0；眼動固視時間與固視點皆 0；IPAQ = 0 且未填問卷；椅子起站 = 0；"
        "BMI < 12 或 > 60（BMI 與握力）；注視% > 1.01；閱讀時間 < 固視時間",
        "TC-R151 總體閱讀時間 13276 秒保留原值（極端值，未設為缺值；中位數計算也包含此值）",
        "「補值後資料」性別、教育程度為原文字；「補值後資料(分析用)」為數值（男=1、教育年數）",
        "注意：GDS、BSRS、IPAQ、椅子起站、握力、MoCA 缺值約 47–66%，補值後這些變數會有大量相同值，分析時請搭配「補值標記」判讀",
    ]})

    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        shown_df.to_excel(w, sheet_name="補值後資料", index=False)
        ana_df.to_excel(w, sheet_name="補值後資料(分析用)", index=False)
        flag.to_excel(w, sheet_name="補值標記", index=False)
        summary.to_excel(w, sheet_name="補值摘要", index=False)
        detail.to_excel(w, sheet_name="補值明細", index=False)
        note.to_excel(w, sheet_name="說明", index=False)
        head = PatternFill("solid", fgColor="DCE6F1")
        imp = PatternFill("solid", fgColor="FFF2CC")
        for ws in w.book.worksheets:
            ws.freeze_panes = "C2" if ws.title.startswith("補值後資料") else "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = head
            for cells in ws.columns:
                width = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells[:300])
                ws.column_dimensions[cells[0].column_letter].width = min(max(8, width + 2), 70)
        # 補值的格子標黃色
        for sheet in ("補值後資料", "補值後資料(分析用)"):
            ws = w.book[sheet]
            for j, short in enumerate(FEATS.values()):
                for r, m in enumerate(flag[short].values):
                    if m:
                        ws.cell(row=r + 2, column=j + 3).fill = imp

    pd.set_option("display.width", 220)
    print(summary.drop(columns=["原欄名"]).to_string(index=False))
    print(f"補值 {len(detail)} 格；輸出: {OUT}")


if __name__ == "__main__":
    main()
