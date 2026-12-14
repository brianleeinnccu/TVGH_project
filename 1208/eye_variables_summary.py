"""
智慧眼鏡 CogiEye（認知測驗）與 ReadEye（閱讀眼動）變數整理。

資料：1202_new_version/dataset/智慧眼鏡總表-1151006_更新版.xlsx（唯讀，不修改原檔），只保留有編號的列（1000 筆）
範圍：
  CogiEye：Z–BK（面向數目；六面向各「難度、正確率、時間分數、總分」；Domain 7、8；總分；正確／錯誤／未作答次數；AI 選題）
  ReadEye：BL–BS（注視時間百分比、眨眼次數、總體閱讀時間、總體固視時間、平均固視時間、固視點數量、兩種長固視點數量）
有效值：
  ReadEye 沿用 1202_new_version/pearson_pvalue.py 的缺值判定（文字、固視時間與固視點皆 0、注視% > 1.01、閱讀時間 < 固視時間）
  CogiEye 目前分析沒有清理規則，此處只「標出」可疑值，不剔除
輸出：1208/eye_variables_summary.xlsx
  說明、變數清單、CogiEye各面向、可疑值清單、ReadEye缺值_門診科別
"""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.utils import column_index_from_string as col_idx, get_column_letter

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "1202_new_version" / "dataset" / "智慧眼鏡總表-1151006_更新版.xlsx"

DOMAINS = {"定向": "AA", "數字串": "AE", "記憶力": "AI", "反向數字串": "AM", "文字": "AQ", "解謎": "AU"}
PART_DESC = {"難度": ("題目難度等級", "0–3"), "正確率": ("該面向答對比例（3 題：0、1/3、2/3、1）", "0–1"),
             "時間分數": ("作答速度分數，越快越高", "0–3.33"), "總分": ("面向分數（綜合正確率與時間）", "0–100")}
EYE = {
    "BL": ("注視時間百分比", "閱讀時視線落在文字區的時間比例", "0–1", "保留"),
    "BM": ("眨眼次數", "閱讀過程中的眨眼次數", "≥ 0（次）", "保留"),
    "BN": ("總體閱讀時間", "完成閱讀作業的總時間", "> 0（秒）", "保留"),
    "BO": ("總體固視時間", "所有固視點的時間加總", "≥ 0（秒）", "刪除：與固視點數量 r=0.88、長固視點300-1000ms r=0.93"),
    "BP": ("平均固視時間", "每個固視點平均停留時間（= 總體固視時間 ÷ 固視點數量）", "≥ 0（秒）", "保留"),
    "BQ": ("固視點數量", "閱讀過程中的固視點個數", "≥ 0（個）", "保留"),
    "BR": ("長固視點300-1000ms", "停留 300–1000 ms 的固視點個數", "≥ 0（個）", "刪除：與總體固視時間 r=0.93、固視點數量 r=0.85"),
    "BS": ("長固視點1000ms以上", "停留 ≥ 1000 ms 的固視點個數", "≥ 0（個）", "保留"),
}


def num(df, c):
    return pd.to_numeric(df[col_idx(c) - 1], errors="coerce")


def describe(v):
    v = v.dropna()
    if len(v) == 0:
        return {}
    q1, med, q3 = v.quantile([.25, .5, .75])
    return {"最小": v.min(), "Q1": q1, "中位數": med, "Q3": q3, "最大": v.max(), "平均": v.mean(),
            "標準差": v.std(), "0值筆數": int((v == 0).sum())}


def main():
    raw = pd.read_excel(SRC, header=None)
    df = raw.iloc[1:].copy()
    df.index = df.index + 1                              # Excel 列號
    df = df[df[0].notna()]
    n = len(df)
    ids = df[0]
    header = lambda c: str(raw.iloc[0, col_idx(c) - 1]).replace("\n", " ").strip()

    rows, flags = [], []

    def flag(mask, var, problem, handling, values):
        for i in df.index[mask.fillna(False)]:
            flags.append({"編號": ids[i], "Excel列號": i, "變數": var, "值": values[i], "問題": problem, "現行處理": handling})

    def add(system, c, name, desc, rng, used, valid, note=""):
        has = df[col_idx(c) - 1].notna().sum()
        rows.append({"系統": system, "原欄": c, "原始欄名": header(c), "變數": name, "說明": desc, "合理範圍": rng,
                     "有值筆數": int(has), "有效筆數": int(valid.notna().sum()),
                     "缺值%": round((1 - valid.notna().sum() / n) * 100, 1),
                     **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in describe(valid).items()},
                     "目前18特徵分析": used, "備註": note})

    # ---------------- CogiEye ----------------
    add("CogiEye", "Z", "面向數目", "本次測驗的面向數", "6", "未納入", num(df, "Z"), "全部為 6，常數")
    dom_rows = []
    for d, start in DOMAINS.items():
        s = col_idx(start)
        parts = {}
        for k, part in enumerate(PART_DESC):
            letter = get_column_letter(s + k)
            v = num(df, letter)
            parts[part] = v
            note = []
            if part == "正確率" and (v > 1).any():
                note.append(f"{int((v > 1).sum())} 筆 = 3（超出 0–1）")
                flag(v > 1, f"{d}_正確率", "正確率 > 1", "未處理（僅標出）", v)
            if part == "時間分數" and (v > 3.34).any():
                note.append(f"{int((v > 3.34).sum())} 筆 > 3.33（最大 {v.max():.1f}）")
                flag(v > 3.34, f"{d}_時間分數", "時間分數 > 3.33", "未處理（僅標出）", v)
            if part == "難度":
                note.append("難度分布 " + "、".join(f"{int(a)}:{b}" for a, b in v.value_counts().sort_index().items()))
            add("CogiEye", letter, f"{d}_{part}", f"{d}：{PART_DESC[part][0]}", PART_DESC[part][1],
                "未納入（以 BG 總分代表）", v, "；".join(note))
        allzero = (parts["難度"] == 0) & (parts["正確率"] == 0) & (parts["時間分數"] == 0) & (parts["總分"] == 0)
        flag(allzero, f"{d}（四項）", "難度、正確率、時間分數、總分皆 0（可能未施測）", "未處理（僅標出）",
             pd.Series(0, index=df.index))
        t = parts["總分"].dropna()
        dom_rows.append({"面向": d, "有效筆數": len(t), "總分中位數": round(t.median(), 1),
                         "總分平均": round(t.mean(), 1), "總分標準差": round(t.std(), 1),
                         "總分=0 筆數": int((t == 0).sum()), "四項皆0 筆數": int(allzero.sum()),
                         "難度=3 比例%": round((parts["難度"] == 3).mean() * 100, 1),
                         "正確率=1 比例%": round((parts["正確率"] == 1).mean() * 100, 1),
                         "正確率異常(>1)": int((parts["正確率"] > 1).sum()),
                         "時間分數異常(>3.33)": int((parts["時間分數"] > 3.34).sum())})
    for c in ["AY", "AZ", "BA", "BB", "BC", "BD", "BE", "BF"]:
        add("CogiEye", c, header(c), "第 7、8 面向（未啟用）", "—", "未納入", num(df, c), "全部為 0，未使用")
    add("CogiEye", "BG", "總分", "六面向綜合總分", "0–100", "保留（變數名「總分」）", num(df, "BG"),
        f"總分 = 0：{', '.join(ids[num(df, 'BG') == 0])}")
    flag(num(df, "BG") == 0, "總分", "總分 = 0", "未處理（僅標出）", num(df, "BG"))
    tot_q = num(df, "BH") + num(df, "BI") + num(df, "BJ")
    for c, nm, desc in [("BH", "正確次數", "答對題數"), ("BI", "錯誤次數", "答錯題數"), ("BJ", "未作答次數", "未作答題數")]:
        add("CogiEye", c, nm, desc, "0–18", "未納入", num(df, c),
            f"正確＋錯誤＋未作答 ≠ 18 的有 {int((tot_q != 18).sum() - tot_q.isna().sum())} 筆（題數不完整）" if c == "BH" else "")
    flag((tot_q != 18) & tot_q.notna(), "正確＋錯誤＋未作答", "題數合計 ≠ 18（測驗可能未完成）", "未處理（僅標出）", tot_q)
    ai = df[col_idx("BK") - 1].map({True: 1, False: 0})
    add("CogiEye", "BK", "AI選題與否", "是否由 AI 選題（1 = 是）", "0／1", "未納入", ai, f"是：{int(ai.sum())} 筆")

    # ---------------- ReadEye ----------------
    e = {c: num(df, c) for c in EYE}
    txt = {c: df[col_idx(c) - 1].notna() & e[c].isna() for c in EYE}
    zero = (e["BO"] == 0) & (e["BQ"] == 0)
    valid = {c: e[c].mask(zero) for c in EYE}
    valid["BL"] = valid["BL"].mask(e["BL"] > 1.01)
    valid["BN"] = valid["BN"].mask(e["BN"] < e["BO"])
    for c, (nm, desc, rng, used) in EYE.items():
        note = []
        if txt[c].any():
            note.append("文字值：" + "、".join(f"{k}×{v}" for k, v in df.loc[txt[c], col_idx(c) - 1].astype(str).value_counts().items()))
        note.append(f"固視時間與固視點皆 0 → 缺值 {int((zero & e[c].notna()).sum())} 筆")
        if c == "BL":
            note.append(f"> 1.01 → 缺值 {int((e['BL'] > 1.01).sum())} 筆（值 {e['BL'][e['BL'] > 1.01].tolist()}）")
        if c == "BN":
            note.append(f"閱讀時間 < 固視時間 → 缺值 {int((e['BN'] < e['BO']).sum())} 筆；最大 {e['BN'].max():.0f} 秒（{ids[e['BN'].idxmax()]}）")
        if c == "BM":
            note.append(f"眨眼 = 0 有 {int((valid['BM'] == 0).sum())} 筆（可能為儀器未偵測）；最大 {e['BM'].max():.0f}")
        if c == "BS":
            note.append("過半為 0，分布高度右偏")
        add("ReadEye", c, nm, desc, rng, used, valid[c], "；".join(note))
    flag(zero, "眼動（8 項）", "總體固視時間與固視點數量皆 0", "8 個眼動變數設為缺值", e["BQ"])
    flag(e["BL"] > 1.01, "注視時間百分比", "> 1.01（比例不可能超過 1）", "設為缺值", e["BL"])
    flag(e["BN"] < e["BO"], "總體閱讀時間", "閱讀時間 < 固視時間（不合理）", "閱讀時間設為缺值", e["BN"])
    flag(e["BN"] > 500, "總體閱讀時間", "極端值（> 500 秒）", "保留（未剔除）", e["BN"])
    flag(valid["BM"] == 0, "眨眼次數", "眨眼 = 0", "保留（未剔除）", e["BM"])
    for c in EYE:
        flag(txt[c], EYE[c][0], "文字值", "設為缺值", df[col_idx(c) - 1])

    # ---------------- 缺值與門診科別 ----------------
    has_eye = valid["BQ"].notna()
    dept = df[1].fillna("（空白）")
    miss = pd.DataFrame({"總人數": dept.value_counts(),
                         "有 ReadEye": dept[has_eye].value_counts(),
                         "無 ReadEye": dept[~has_eye].value_counts()}).fillna(0).astype(int)
    miss["ReadEye 缺值%"] = (miss["無 ReadEye"] / miss["總人數"] * 100).round(1)
    miss = miss.sort_values("總人數", ascending=False).reset_index(names="門診科別")
    has_cog = num(df, "BG").notna()

    note = pd.DataFrame({"說明": [
        f"資料：{SRC.relative_to(HERE.parent)}（唯讀），有編號的列 {n} 筆（同一編號可能重複，例如追蹤或未記名，共 {int(ids.duplicated(keep=False).sum())} 筆編號重複）",
        "CogiEye（Z–BK）：智慧眼鏡認知測驗，六面向（定向、數字串、記憶力、反向數字串、文字、解謎），每面向 3 題、共 18 題",
        "  每面向有 難度、正確率、時間分數、總分 四欄；Domain 7、8 全為 0（未啟用）；BG「總分」為六面向綜合分數",
        "ReadEye（BL–BS）：閱讀作業中的眼動指標，共 8 個",
        "有效筆數：ReadEye 依 pearson_pvalue.py 的規則清理後的筆數；CogiEye 沒有清理規則，可疑值只在「可疑值清單」標出",
        f"有 CogiEye 總分 {int(has_cog.sum())} 筆；有效 ReadEye {int(has_eye.sum())} 筆；兩者皆有 {int((has_cog & has_eye).sum())} 筆；"
        f"有 CogiEye 但無 ReadEye {int((has_cog & ~has_eye).sum())} 筆",
        "目前18特徵分析：1202_new_version 的 Pearson 篩選（|r| ≥ 0.8 刪除）後保留的變數；CogiEye 只用 BG 總分",
        "說明欄的變數意義依欄名推定，若有儀器原廠定義請以原廠為準",
    ]})

    with pd.ExcelWriter(HERE / "eye_variables_summary.xlsx") as w:
        note.to_excel(w, sheet_name="說明", index=False)
        pd.DataFrame(rows).to_excel(w, sheet_name="變數清單", index=False)
        pd.DataFrame(dom_rows).to_excel(w, sheet_name="CogiEye各面向", index=False)
        pd.DataFrame(flags).to_excel(w, sheet_name="可疑值清單", index=False)
        miss.to_excel(w, sheet_name="ReadEye缺值_門診科別", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            for cells in ws.columns:
                width = max(sum(2 if ord(ch) > 127 else 1 for ch in str(c.value or "")) for c in cells)
                ws.column_dimensions[cells[0].column_letter].width = min(max(8, width + 2), 70)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 60)
    r = pd.DataFrame(rows)
    print(r[r["系統"] == "ReadEye"][["原欄", "變數", "有效筆數", "缺值%", "中位數", "Q1", "Q3", "最大", "0值筆數", "目前18特徵分析"]].to_string(index=False))
    print(pd.DataFrame(dom_rows).to_string(index=False))
    f = pd.DataFrame(flags)
    print(f.groupby(["變數", "問題"]).size().to_string())
    print(miss.to_string(index=False))
    print(note["說明"].iloc[5])


if __name__ == "__main__":
    main()
