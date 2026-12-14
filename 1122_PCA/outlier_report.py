"""
PCA 用的 14 個特徵（13 個連續變數 + 性別）異常值清單：每個特徵一個工作表。

每個工作表欄位：
  Excel列號 | 受試者個人欄位（編號～主要語言）| 該特徵數值 | 相關欄位 | 嚴重度 | 異常類型 | 是否進PCA

「是否進PCA」= 依 pca_13features.load_data() 的前處理後，13 個特徵皆不缺值（complete case）。
程式已處理成缺值的情況（握力未測 = 0、IPAQ 未填問卷 = 0、眼動紀錄失敗）不列為異常。

輸出：PCA_1122/異常值檢查_各特徵.xlsx
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import pca_13features as pca13

BASE_DIR = Path(__file__).resolve().parent
OUT_PATH = BASE_DIR / "異常值檢查_各特徵.xlsx"

PERSONAL_COLS = ["編號", "門診科別", "測驗日期", "受測者\n姓名", "第二次追蹤\n(Y/N)", "第三次追蹤\n(Y/N)",
                 "性別", "年紀", "教育程度", "主要語言"]
COG = ["定向_總分", "數字串_總分", "記憶力_總分", "反向數字串_總分", "文字_總分", "解謎_總分"]
EYE_TOTAL, EYE_MEAN = "總體固視時間(秒)", "平均固視時間(秒)"
EYE_LONG, EYE_N, READ = "較長固視點數量 ( 300-1000 ms )", "固視點數量", "總體閱讀時間(秒)"
GRIP, GRIP_MAX, BMI, H, W = "校正後最大握力", "握力最高值", "B\nM\nI", "首診身高", "首診體重"
MET, MET_LV = "IPAQ_TOTAL MET", "IPAQ_分級"
IPAQ_CAP = 19278  # IPAQ 截斷規則：每類活動每天最多 180 分鐘 → (8 + 4 + 3.3) × 180 × 7

FEATURES = {  # 工作表名稱 -> (特徵欄位, 相關欄位)
    "年紀": ("年紀", []),
    "性別": ("性別", []),
    **{c.removesuffix("_總分"): (c, [x for x in COG if x != c]) for c in COG},
    "總體固視時間": (EYE_TOTAL, [READ, EYE_MEAN, EYE_N]),
    "平均固視時間": (EYE_MEAN, [EYE_TOTAL, EYE_N]),
    "較長固視點300-1000ms": (EYE_LONG, [EYE_N, EYE_TOTAL]),
    "固視點數量": (EYE_N, [EYE_TOTAL, EYE_MEAN, EYE_LONG]),
    "校正後最大握力": (GRIP, [GRIP_MAX, BMI, H, W]),
    "IPAQ_MET": (MET, [MET_LV]),
}

HIGH, MID, LOW = "高", "中", "低"


def upper_fence(s: pd.Series, k: float = 3.0) -> float:
    q1, q3 = s.quantile([0.25, 0.75])
    return q3 + k * (q3 - q1)


def find_anomalies(raw: pd.DataFrame) -> dict[str, dict[int, list[tuple[str, str]]]]:
    """回傳 {工作表: {列 index: [(嚴重度, 說明), ...]}}"""
    n = lambda c: pd.to_numeric(raw[c], errors="coerce")
    out: dict[str, dict[int, list]] = {sheet: defaultdict(list) for sheet in FEATURES}

    def flag(sheet, mask, level, msg):
        for i in raw.index[mask.fillna(False)]:
            out[sheet][i].append((level, msg(i) if callable(msg) else msg))

    def text_values(sheet, col):
        s = raw[col]
        flag(sheet, s.notna() & pd.to_numeric(s, errors="coerce").isna(), MID,
             lambda i: f"非數值文字「{raw.at[i, col]}」（程式視為缺值）")

    # 年紀、性別：同一編號前後不一致（TVH 不是個人 ID，另外標註）
    ids = raw["編號"]
    for sheet, col in [("年紀", "年紀"), ("性別", "性別")]:
        nuniq = raw.groupby("編號")[col].transform("nunique")
        values = raw.groupby("編號")[col].transform(lambda s: "、".join(map(str, sorted(s.dropna().unique()))))
        flag(sheet, (nuniq > 1) & (ids != "TVH"), HIGH, lambda i: f"同一編號出現不同{col}：{values[i]}")
        flag(sheet, ids == "TVH", MID, "編號 TVH 為機構代碼，無法辨識個人")
        flag(sheet, raw[col].isna(), LOW, f"{col}缺值")
    age = n("年紀")
    flag("年紀", age < 40, LOW, lambda i: f"年紀 {age[i]:.0f} 歲，明顯低於樣本主體")

    # 認知：0 分（≥3 項為 0 多半是測驗中斷）
    C = raw[COG].apply(pd.to_numeric, errors="coerce")
    n_zero = (C == 0).sum(axis=1)
    for c in COG:
        sheet = c.removesuffix("_總分")
        flag(sheet, (C[c] == 0) & (n_zero >= 3), HIGH,
             lambda i: f"0 分，且 6 項中有 {n_zero[i]} 項為 0（疑似測驗中斷）")
        flag(sheet, (C[c] == 0) & (n_zero < 3), LOW, "0 分（其他項有分數，可能為真實 0 分）")
        flag(sheet, (C[c] < 0) | (C[c] > 100), HIGH, "超出 0–100 範圍")

    # 眼動
    tf, mf, nf, lf, rt = n(EYE_TOTAL), n(EYE_MEAN), n(EYE_N), n(EYE_LONG), n(READ)
    valid = tf > 0  # 總體固視時間 = 0 為紀錄失敗，程式已設缺值
    for sheet, col in [("總體固視時間", EYE_TOTAL), ("平均固視時間", EYE_MEAN),
                       ("較長固視點300-1000ms", EYE_LONG), ("固視點數量", EYE_N)]:
        text_values(sheet, col)
        s = n(col)
        fence = upper_fence(s[valid])
        flag(sheet, valid & (s > fence), MID, lambda i, s=s, f=fence: f"極端高值 {s[i]:g}（> Q3 + 3×IQR = {f:.3g}）")

    flag("總體固視時間", valid & (tf > rt), HIGH,
         lambda i: f"總體固視時間 {tf[i]:g} 秒 > 總體閱讀時間 {rt[i]:g} 秒")
    calc = tf / nf
    mismatch = valid & (nf > 0) & mf.notna() & ((calc - mf).abs() / mf > 0.05)
    msg = lambda i: f"平均固視 {mf[i]:g} ≠ 總固視時間/點數 = {calc[i]:.3f}"
    flag("平均固視時間", mismatch, HIGH, msg)
    flag("固視點數量", mismatch, HIGH, msg)
    flag("較長固視點300-1000ms", lf > nf, HIGH, lambda i: f"較長固視點 {lf[i]:g} > 總固視點數量 {nf[i]:g}")
    flag("較長固視點300-1000ms", lf.notna() & (lf % 1 != 0), HIGH, lambda i: f"次數為小數 {lf[i]:g}")
    flag("固視點數量", nf.notna() & (nf % 1 != 0), HIGH, lambda i: f"次數為小數 {nf[i]:g}")

    # 握力
    g, gm, bmi, h, w = n(GRIP), n(GRIP_MAX), n(BMI), n(H), n(W)
    expect = gm / bmi
    flag("校正後最大握力", (g > 0) & ((g - expect).abs() > 0.01), HIGH,
         lambda i: f"≠ 握力最高值/BMI = {expect[i]:.3f}（反推除數 {gm[i] / g[i]:.2f}，疑似公式參照錯誤）")
    flag("校正後最大握力", (g > 0) & ((h < 130) | (h > 210)), HIGH, lambda i: f"身高 {h[i]:g} cm 不合理，BMI 連帶錯誤")
    calc_bmi = w / (h / 100) ** 2
    flag("校正後最大握力", (g > 0) & ((calc_bmi - bmi).abs() > 1) & h.between(130, 210), MID,
         lambda i: f"BMI {bmi[i]:.1f} 與身高體重算出的 {calc_bmi[i]:.1f} 不符")
    flag("校正後最大握力", (g > 0) & ((bmi < 15) | (bmi > 45)), MID, lambda i: f"BMI {bmi[i]:.1f} 不合理")

    # IPAQ
    met, lv = n(MET), raw[MET_LV]
    flag("IPAQ_MET", met > IPAQ_CAP, HIGH, lambda i: f"MET {met[i]:g} 超過 IPAQ 截斷上限 {IPAQ_CAP}")
    fence = upper_fence(met[met > 0])
    flag("IPAQ_MET", (met > fence) & (met <= IPAQ_CAP), LOW,
         lambda i: f"極端高值 {met[i]:g}（> Q3 + 3×IQR = {fence:.0f}，在 IPAQ 上限內）")
    flag("IPAQ_MET", (met > 0) & lv.isna(), MID, "MET > 0 但 IPAQ_分級空白")
    return out


def write_excel(raw: pd.DataFrame, anomalies: dict, in_pca: pd.Series) -> None:
    order = {HIGH: 0, MID: 1, LOW: 2}
    summary, sheets = [], {}
    for sheet, (col, related) in FEATURES.items():
        rows = []
        for i, items in anomalies[sheet].items():
            items = sorted(set(items), key=lambda x: order[x[0]])
            rec = {"Excel列號": i + 2, **raw.loc[i, PERSONAL_COLS].to_dict()}
            if col not in PERSONAL_COLS:
                rec[col] = raw.at[i, col]
            rec.update({c: raw.at[i, c] for c in related})
            rec["嚴重度"] = items[0][0]
            rec["異常類型"] = "；".join(m for _, m in items)
            rec["是否進PCA"] = "是" if in_pca[i] else "否"
            rows.append(rec)
        df = pd.DataFrame(rows, columns=["Excel列號", *PERSONAL_COLS,
                                         *([col] if col not in PERSONAL_COLS else []), *related,
                                         "嚴重度", "異常類型", "是否進PCA"])
        if len(df):
            df = df.sort_values(["嚴重度", "Excel列號"], key=lambda s: s.map(order) if s.name == "嚴重度" else s)
        df.columns = [c.replace("\n", "") for c in df.columns]
        sheets[sheet] = (df, col.replace("\n", ""))
        summary.append({"工作表": sheet, "原始欄位": col, "異常列數": len(df),
                        **{f"嚴重度{lv}": int((df["嚴重度"] == lv).sum()) if len(df) else 0 for lv in order},
                        "其中進PCA": int((df["是否進PCA"] == "是").sum()) if len(df) else 0})

    fills = {HIGH: "F8CBAD", MID: "FFE699", LOW: "E2EFDA"}
    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as xw:
        pd.DataFrame(summary).to_excel(xw, sheet_name="總覽", index=False)
        for sheet, (df, col) in sheets.items():
            df.to_excel(xw, sheet_name=sheet, index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2" if ws.title != "總覽" else "A2"
            header = [c.value for c in ws[1]]
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            for j, name in enumerate(header, 1):
                width = 60 if name == "異常類型" else min(max(len(str(name)) * 2 + 2, 10), 22)
                ws.column_dimensions[get_column_letter(j)].width = width
            if ws.title == "總覽":
                continue
            feat_col = sheets[ws.title][1]
            sev_j = header.index("嚴重度") + 1
            feat_j = header.index(feat_col) + 1
            for r in range(2, ws.max_row + 1):
                ws.cell(r, sev_j).fill = PatternFill("solid", fgColor=fills[ws.cell(r, sev_j).value])
                ws.cell(r, feat_j).font = Font(bold=True, color="C00000")
                ws.cell(r, header.index("測驗日期") + 1).number_format = "yyyy-mm-dd"
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"輸出：{OUT_PATH}")


def main() -> None:
    raw = pd.read_excel(pca13.base.DATA_PATH)
    df = pca13.load_data()
    in_pca = df[pca13.FEATURES].notna().all(axis=1)
    write_excel(raw, find_anomalies(raw), in_pca)


if __name__ == "__main__":
    main()
