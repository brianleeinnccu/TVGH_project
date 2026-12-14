"""
依 |r| ≥ 0.8 篩選後保留 / 刪除的變數清單，輸出 Excel。
資料與缺值判定同 pearson_pvalue.py（原資料集，不補值，成對刪除）。
輸出：1202_new_version/Pearson/特徵篩選_r0.8.xlsx
"""
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

from pearson_pvalue import OUT_DIR, load_raw
from scipy import stats

OUT = OUT_DIR / "特徵篩選_r0.8.xlsx"
DOMAIN = [("人口學", "性別(男=1)", "G"), ("人口學", "年紀", "H"), ("人口學", "教育年數", "I"),
          ("身體", "BMI", "O"), ("身體", "校正後最大握力", "P"),
          ("認知", "MMSE", "R"), ("認知", "MoCA", "S"), ("認知", "總分", "BG"),
          ("情緒", "BSRS", "T"), ("情緒", "GDS", "U"),
          ("眼動", "注視時間百分比", "BL"), ("眼動", "眨眼次數", "BM"), ("眼動", "總體閱讀時間", "BN"),
          ("眼動", "總體固視時間", "BO"), ("眼動", "平均固視時間", "BP"), ("眼動", "固視點數量", "BQ"),
          ("眼動", "長固視點300-1000ms", "BR"), ("眼動", "長固視點1000ms以上", "BS"),
          ("運動", "IPAQ_MET", "CP"), ("運動", "椅子起站五次時間", "EA"), ("運動", "SPPB", "EB")]
DROP = {"總體固視時間": "與固視點數量 r = 0.88、長固視點300-1000ms r = 0.93、長固視點1000ms以上 r = 0.81",
        "長固視點300-1000ms": "與總體固視時間 r = 0.93、固視點數量 r = 0.85",
        "SPPB": "只有 9 筆有效值（缺值 99%），且與椅子起站五次時間 r = -0.90"}


def main():
    d = load_raw()
    n = len(d)
    rows = []
    for dom, v, c in DOMAIN:
        valid = int(d[v].notna().sum())
        rows.append({"面向": dom, "變數": v, "原欄": c, "有效人數": valid,
                     "缺值%": round(100 - valid / n * 100, 1),
                     "決定": "刪除" if v in DROP else "保留", "原因": DROP.get(v, "")})
    allv = pd.DataFrame(rows)
    keep = allv[allv["決定"] == "保留"].drop(columns=["決定", "原因"]).reset_index(drop=True)
    keep.insert(0, "#", range(1, len(keep) + 1))
    drop = allv[allv["決定"] == "刪除"].drop(columns=["決定"]).reset_index(drop=True)

    kv = list(keep["變數"])
    R = d[kv].corr()
    pairs = []
    for i, a in enumerate(kv):
        for b in kv[i + 1:]:
            pr = d[[a, b]].dropna()
            r, p = stats.pearsonr(pr[a], pr[b])
            pairs.append({"變數A": a, "變數B": b, "r": round(r, 3), "|r|": round(abs(r), 3),
                          "p-value": float(f"{p:.3g}"), "樣本數": len(pr)})
    pairs = pd.DataFrame(pairs).sort_values("|r|", ascending=False).head(15)

    note = pd.DataFrame({"說明": [
        "資料：dataset/智慧眼鏡總表-1151006_更新版.xlsx（唯讀，未修改），受試者 1000 人",
        "相關：Pearson，原資料集未補值，成對刪除；缺值判定同 pearson_pvalue.py",
        "篩選規則：|r| ≥ 0.8 視為高度共線性，每組保留資訊較多、較不重複的變數",
        f"結果：21 個變數刪除 {len(drop)} 個，保留 {len(keep)} 個；保留變數兩兩 |r| 最大為 {pairs['|r|'].max():.3f}（< 0.8）",
        "注意：GDS、BSRS、IPAQ、椅子起站、握力、MoCA 缺值約 47–66%，PCA / 分群前需補值",
    ]})

    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        keep.to_excel(w, sheet_name="保留變數(18)", index=False)
        drop.to_excel(w, sheet_name="刪除變數(3)", index=False)
        allv.to_excel(w, sheet_name="全部變數", index=False)
        pairs.to_excel(w, sheet_name="保留變數最高相關前15對", index=False)
        R.round(3).to_excel(w, sheet_name="保留變數r矩陣")
        note.to_excel(w, sheet_name="說明", index=False)
        head = PatternFill("solid", fgColor="DCE6F1")
        red = PatternFill("solid", fgColor="FBE3D6")
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2" if ws.title == "保留變數r矩陣" else "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = head
                cell.alignment = Alignment(horizontal="center")
            for cells in ws.columns:
                width = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells)
                ws.column_dimensions[cells[0].column_letter].width = min(max(8, width + 2), 80)
        ws = w.book["全部變數"]
        for row in ws.iter_rows(min_row=2):
            if row[5].value == "刪除":
                for c in row:
                    c.fill = red
    print(keep.to_string(index=False))
    print(f"輸出: {OUT}")


if __name__ == "__main__":
    main()
