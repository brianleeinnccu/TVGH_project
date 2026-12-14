"""
檢查原資料集（智慧眼鏡總表-1151006.xlsx）中 21 個選取變數的異常值。

變數（原欄）：性別 G、年紀 H、教育程度 I、BMI O、校正後最大握力 P、測驗時MMSE R、MoCA S、BSRS T、
GDS U、總分 BG、眼動 BL~BS、IPAQ_TOTAL MET CP、椅子起站五次時間 EA、SPPB總分 EB

等級：
  高 ─ 超出量表/生理可能範圍，或欄位間邏輯矛盾 → 幾乎確定是資料錯誤，建議回原始紀錄更正
  中 ─ 統計極端值（< Q1 − 3×IQR 或 > Q3 + 3×IQR）或可疑型態 → 需確認
  低 ─ 非數值文字、合理但少見的值 → 知悉即可

輸出：TVGH_project/異常值檢查_21變數.xlsx（摘要、明細、同編號資料不一致）
同一編號多列多為重複回診，量表分數變動屬正常，只檢查性別、教育程度與年紀。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.utils import column_index_from_string as col_idx

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "智慧眼鏡總表-1151006.xlsx"
OUT = ROOT / "異常值檢查_21變數.xlsx"

COLS = {  # 原欄 -> 顯示名稱
    "G": "性別", "H": "年紀", "I": "教育程度", "O": "BMI", "P": "校正後最大握力",
    "R": "測驗時MMSE", "S": "MoCA", "T": "BSRS", "U": "GDS", "BG": "總分",
    "BL": "注視時間(百分比)", "BM": "眨眼次數", "BN": "總體閱讀時間(秒)", "BO": "總體固視時間(秒)",
    "BP": "平均固視時間(秒)", "BQ": "固視點數量", "BR": "較長固視點(300-1000ms)",
    "BS": "較長固視點(1000ms以上)", "CP": "IPAQ_TOTAL MET", "EA": "椅子起站五次時間(秒)", "EB": "SPPB總分",
}
HIGH, MID, LOW = "高", "中", "低"
IPAQ_CAP = 19278  # 每類活動每天最多 180 分鐘：(8 + 4 + 3.3) × 180 × 7
RANGES = {"R": (0, 30), "S": (0, 30), "T": (0, 20), "U": (0, 15), "BG": (0, 100), "EB": (0, 12)}
IQR_COLS = ["O", "P", "BM", "BN", "BO", "BP", "BQ", "BR", "BS", "CP", "EA"]


def main() -> None:
    raw = pd.read_excel(SRC, header=None)
    df = raw.iloc[1:].copy()
    df.columns = range(df.shape[1])
    df.index = df.index + 1  # = Excel 列號
    col = lambda c: df[col_idx(c) - 1]
    num = {c: pd.to_numeric(col(c), errors="coerce") for c in COLS}
    for c in ["M", "N", "DT", "CQ"]:
        num[c] = pd.to_numeric(col(c), errors="coerce") if c != "CQ" else col(c)
    ids = col("A")
    grip_trials = df[[col_idx(c) - 1 for c in ["DN", "DO", "DP", "DQ", "DR", "DS"]]].apply(pd.to_numeric, errors="coerce")

    rows = []

    def flag(c, mask, level, msg):
        for i in df.index[mask.fillna(False)]:
            rows.append({"Excel列號": i, "編號": ids[i], "變數": COLS.get(c, c), "原欄": c,
                         "數值": col(c)[i], "等級": level, "說明": msg(i) if callable(msg) else msg})

    # 1. 非數值文字
    for c in COLS:
        if c in ("G", "I"):
            continue
        s = col(c)
        flag(c, s.notna() & num[c].isna(), LOW, lambda i, s=s: f"非數值文字「{s[i]}」")

    # 2. 性別、教育程度
    flag("G", col("G").notna() & ~col("G").isin(["男", "女"]), HIGH, "性別不是男/女")
    flag("I", col("I").isin(["無"]), LOW, "教育程度填「無」，需確認是否等同未就學")

    # 3. 年紀
    a = num["H"]
    flag("H", (a < 18) | (a > 110), HIGH, "年紀超出合理範圍")
    flag("H", (a >= 18) & (a < 40), LOW, "年紀 < 40，需確認是否符合收案條件")

    # 4. BMI（= 體重 / 身高²），連帶影響校正後握力（= 握力最高值 / BMI）
    b, h, w = num["O"], num["M"], num["N"]
    flag("O", (b < 12) | (b > 60), HIGH,
         lambda i: f"BMI {b[i]:.2f} 不合理；身高 {h[i]:g}、體重 {w[i]:g}，疑似身高打錯（校正後握力也會跟著錯）")
    flag("O", ((b >= 12) & (b < 16)) | ((b > 40) & (b <= 60)), MID,
         lambda i: f"BMI {b[i]:.1f}（身高 {h[i]:g}、體重 {w[i]:g}），極瘦或極胖，需確認")
    flag("O", b.notna() & (h.isna() | w.isna()), LOW, "有 BMI 但身高或體重空白，無法核對")

    # 5. 校正後最大握力
    g = num["P"]
    has_trial = grip_trials.max(axis=1) > 0
    flag("P", (g == 0) & has_trial, HIGH,
         lambda i: f"校正值 = 0，但有原始握力（最大 {grip_trials.loc[i].max():g} kg），握力最高值漏填/漏算")
    flag("P", (g == 0) & ~has_trial, MID, "校正值 = 0 且無原始握力：未測量（分析時應視為缺值）")
    bad_bmi = (b < 12) | (b > 60)
    flag("P", (g > 0) & bad_bmi, HIGH, lambda i: f"BMI 錯誤（{b[i]:.2f}），校正後握力 {g[i]:.3f} 跟著錯")

    # 6. 量表範圍
    for c, (lo, hi) in RANGES.items():
        flag(c, (num[c] < lo) | (num[c] > hi), HIGH, lambda i, c=c, lo=lo, hi=hi: f"超出量表範圍 {lo}–{hi}")
    flag("R", num["R"] < 10, LOW, "MMSE < 10（重度認知障礙），分數可能為真，需確認")
    flag("BG", num["BG"] == 0, MID, "總分 = 0，疑似測驗未完成")

    # 7. 眼動
    bl, bm, bn, bo, bp, bq, br, bs = (num[c] for c in ["BL", "BM", "BN", "BO", "BP", "BQ", "BR", "BS"])
    flag("BL", bl > 1.01, HIGH, "注視時間百分比應為 0–1")
    flag("BL", (bl > 1) & (bl <= 1.01), LOW, "略大於 1，應為進位誤差")
    eye_fail = (bo == 0) & (bq == 0)
    flag("BO", eye_fail & (bm == 0), MID, "固視與眨眼皆為 0：眼動儀未收到訊號（紀錄失敗，應視為缺值）")
    minutes = (bo > bn * 1.001) & (bn < 1)
    flag("BN", minutes, HIGH,
         lambda i: f"閱讀時間 {bn[i]:g} 比固視時間 {bo[i]:g} 秒還短；×60 = {bn[i]*60:.1f} 秒，疑似單位為分鐘")
    flag("BN", (bo > bn * 1.001) & (bn >= 1), HIGH,
         lambda i: f"閱讀時間 {bn[i]:g} 秒比固視時間 {bo[i]:g} 秒還短，邏輯矛盾")
    flag("BR", (br + bs) > bq, HIGH, lambda i: f"較長固視點 {br[i]:g}+{bs[i]:g} 多於總固視點 {bq[i]:g}")
    est = bo / bp
    flag("BQ", (bp * bq - bo).abs() > 0.1 * bo, HIGH,
         lambda i: f"固視點數量與「總固視時間 ÷ 平均固視時間 ≈ {est[i]:.0f}」不符")
    flag("BP", col("BP").astype(str).eq("-nan(ind)"), LOW, "-nan(ind)：固視點為 0 時 0÷0 的結果")
    flag("BL", (bl == 0) & bn.notna(), MID, "注視時間 0%")

    # 8. IPAQ
    met = num["CP"]
    flag("CP", met > IPAQ_CAP, HIGH, f"超過 IPAQ 截斷上限 {IPAQ_CAP}（每類活動每天 ≤ 180 分鐘）")
    flag("CP", (met > 0) & num["CQ"].isna(), MID, "MET > 0 但 IPAQ_分級空白")
    flag("CP", (met == 0) & num["CQ"].isna(), LOW, "MET = 0 且 IPAQ_分級空白：未填問卷（分析時應視為缺值）")

    # 9. 椅子起站
    ea = num["EA"]
    flag("EA", ea < 4, HIGH, "連續站立坐下五次 < 4 秒，生理上不可能（0 多半是未測）")
    flag("EA", ea > 30, LOW, "> 30 秒，下肢功能很差，可能為真")

    # 10. 統計極端值（3×IQR），已被高等級標記的不重複
    flagged_high = {(r["Excel列號"], r["原欄"]) for r in rows if r["等級"] == HIGH}
    for c in IQR_COLS:
        s = num[c]
        s_ok = s[s > 0] if c in ("P", "CP", "BO", "BQ", "BN", "EA") else s  # 0 已另外處理
        q1, q3 = s_ok.quantile([0.25, 0.75])
        lo, hi = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)
        m = ((s < lo) & (s > 0) | (s > hi)) if c in ("P", "CP", "BO", "BQ", "BN", "EA") else ((s < lo) | (s > hi))
        m &= ~pd.Series([(i, c) in flagged_high for i in df.index], index=df.index)
        if c == "CP":
            m &= s <= IPAQ_CAP
        flag(c, m, MID, lambda i, s=s, lo=lo, hi=hi: f"統計極端值（正常範圍約 {max(lo, 0):.4g}–{hi:.4g}）")

    detail = pd.DataFrame(rows)
    order = {HIGH: 0, MID: 1, LOW: 2}
    detail = detail.sort_values(["等級", "原欄", "Excel列號"], key=lambda s: s.map(order) if s.name == "等級" else s)

    # 11. 同一編號多列（多為重複回診，MMSE、握力等本來就會變）：只檢查不該改變的欄位
    #     性別、教育程度不同 → 不一致；年紀相差 > 2 歲 → 不一致。TVH 為院所代碼，非個人編號，略過
    inc = []
    for pid, grp in df.groupby(ids):
        if pid == "TVH" or len(grp) < 2:
            continue
        rows_txt = "、".join(map(str, grp.index))
        for c in ["G", "I"]:
            vals = col(c)[grp.index].dropna().astype(str).unique()
            if len(vals) > 1:
                inc.append({"編號": pid, "列數": len(grp), "變數": COLS[c], "不同的值": "、".join(vals), "Excel列號": rows_txt})
        ages = num["H"][grp.index].dropna()
        if len(ages) and ages.max() - ages.min() > 2:
            inc.append({"編號": pid, "列數": len(grp), "變數": "年紀",
                        "不同的值": "、".join(f"{v:g}" for v in ages.unique()), "Excel列號": rows_txt})
    inconsist = pd.DataFrame(inc)

    summary = (detail.pivot_table(index=["原欄", "變數"], columns="等級", values="Excel列號",
                                  aggfunc="count", fill_value=0)
               .reindex(columns=[HIGH, MID, LOW], fill_value=0))
    summary = summary.reindex([(c, COLS[c]) for c in COLS], fill_value=0).reset_index()
    summary["有效數值筆數"] = [int(num[c].notna().sum()) if c not in ("G", "I") else int(col(c).notna().sum())
                         for c in summary["原欄"]]

    with pd.ExcelWriter(OUT) as w:
        summary.to_excel(w, sheet_name="摘要", index=False)
        detail.to_excel(w, sheet_name="明細", index=False)
        inconsist.to_excel(w, sheet_name="同編號資料不一致", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "A2"
            for colcells in ws.columns:
                width = max(len(str(c.value or "")) for c in colcells[:200])
                ws.column_dimensions[colcells[0].column_letter].width = min(max(8, width * 1.6), 70)

    pd.set_option("display.width", 220)
    print(summary.to_string(index=False))
    print(f"\n明細 {len(detail)} 筆（高 {int((detail['等級'] == HIGH).sum())}、中 {int((detail['等級'] == MID).sum())}、"
          f"低 {int((detail['等級'] == LOW).sum())}）；同編號不一致 {len(inconsist)} 筆")
    print(f"輸出: {OUT}")


if __name__ == "__main__":
    main()
