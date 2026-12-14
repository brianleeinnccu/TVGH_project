"""
依 MannWhitney_兩兩比較/MannWhitney_k{3,4}.xlsx 的兩兩比較結果，排出每個變數的群間高低順序。

排序依據：
  連續變數：各群對其他群 Cliff's δ 的平均（dominance 分數；> 0 表示整體偏高）
            → 與 Mann–Whitney / Kruskal–Wallis 的秩次概念一致，不受中位數同值影響
  性別：男性比例
排名寫法（高 → 低）：相鄰兩群 Holm p < .05 寫「>」；不顯著寫「≈」並標紅
字母標記（compact letter display）：共用同一字母的群 = 兩兩比較不顯著（含非相鄰的配對）
不顯著配對：列出所有 Holm p ≥ .05 的配對（含 p 值），Excel 中標紅底

輸出：MannWhitney_兩兩比較/群間排名_k3_k4.xlsx
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
DIR = HERE / "MannWhitney_兩兩比較"
OUT = DIR / "群間排名_k3_k4.xlsx"
SEX = "性別(男=1)"
ALPHA = 0.05
RED_FILL = PatternFill("solid", fgColor="FFC7CE")
RED_FONT = Font(color="9C0006", bold=True)


def letters_display(groups, sig):
    """Insert-absorb compact letter display. groups 依高→低排序；sig[(a,b)] = 是否顯著。"""
    sets = [set(groups)]
    for a, b in combinations(groups, 2):
        if not sig[frozenset((a, b))]:
            continue
        new = []
        for s in sets:
            if a in s and b in s:
                new += [s - {a}, s - {b}]
            else:
                new.append(s)
        # 去掉被其他集合包含的
        new = [s for s in new if s and not any(s < t for t in new)]
        sets = [set(t) for t in {frozenset(s) for s in new}]
    sets.sort(key=lambda s: min(groups.index(g) for g in s))
    lab = {g: "" for g in groups}
    for i, s in enumerate(sets):
        for g in s:
            lab[g] += "abcdefgh"[i]
    return lab


def rank_k(K):
    xl = pd.read_excel(DIR / f"MannWhitney_k{K}.xlsx", sheet_name=None)
    det, desc = xl["兩兩比較明細"], xl["各群描述統計"]
    full = {f"群{i}": n.split(" ", 1)[0] + " " + n.split(" ", 1)[1]
            for i, n in ((s.split(" ")[0][1:], s) for s in desc["群"].unique())}
    gids = list(full)
    rows = []
    for feat, d in det.groupby("特徵", sort=False):
        pairs = {}
        for _, r in d.iterrows():
            a, b = r["比較"].split(" vs ")
            pairs[frozenset((a, b))] = (r["p（Holm）"], r["Cliff's δ"], a, b)
        sig = {k: v[0] < ALPHA for k, v in pairs.items()}
        ds = desc[desc["特徵"] == feat].copy()
        ds["gid"] = ds["群"].str.split(" ").str[0]
        ds = ds.set_index("gid")

        if feat == SEX:
            score = ds["男性比例%"].to_dict()
            basis = "男性比例"
            show = {g: f"{ds.loc[g, '男性比例%']:.1f}%" for g in gids}
        else:
            score = {g: 0.0 for g in gids}
            for p, dl, a, b in pairs.values():
                score[a] += dl / (K - 1)
                score[b] -= dl / (K - 1)
            basis = "平均 Cliff's δ"
            show = {g: f"{ds.loc[g, '中位數']:g} [{ds.loc[g, 'Q1']:g}–{ds.loc[g, 'Q3']:g}]" for g in gids}
        order = sorted(gids, key=lambda g: -score[g])

        parts, adj_ns = [order[0]], 0
        for a, b in zip(order, order[1:]):
            s = sig[frozenset((a, b))]
            parts += [">" if s else "≈", b]
            adj_ns += not s
        ns = [(a, b, pairs[frozenset((a, b))][0]) for a, b in combinations(order, 2)
              if not sig[frozenset((a, b))]]
        lab = letters_display(order, sig)

        row = {"特徵": feat, "排序依據": basis, "排名（高→低）": " ".join(parts),
               "不顯著配對數": len(ns),
               "不顯著配對（Holm p）": "；".join(f"{a} vs {b} (p={p:.3f})" for a, b, p in ns) or "—"}
        for g in gids:
            row[f"{full[g]} 名次"] = order.index(g) + 1
        for g in gids:
            row[f"{full[g]} 字母"] = lab[g]
        for g in gids:
            row[f"{full[g]} {'男性比例' if feat == SEX else '中位數[IQR]'}"] = show[g]
        row["_ns_pairs"] = {frozenset((a, b)) for a, b, _ in ns}
        rows.append(row)
    return pd.DataFrame(rows), full


def write_sheet(ws, df, full):
    ns_sets = df.pop("_ns_pairs").tolist()
    cols = list(df.columns)
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, r in enumerate(df.itertuples(index=False), start=2):
        ws.append(list(r))
        ns = ns_sets[i - 2]
        if not ns:
            continue
        ns_groups = {g for p in ns for g in p}
        for j, col in enumerate(cols, start=1):
            cell = ws.cell(i, j)
            if col in ("排名（高→低）", "不顯著配對數", "不顯著配對（Holm p）"):
                cell.fill, cell.font = RED_FILL, RED_FONT
            elif col.endswith("字母") or col.endswith("名次"):
                g = next(k for k, v in full.items() if col.startswith(v))
                if g in ns_groups:
                    cell.fill = RED_FILL
    widths = {"特徵": 18, "排序依據": 14, "排名（高→低）": 30, "不顯著配對數": 8, "不顯著配對（Holm p）": 48}
    for j, col in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(j)].width = widths.get(col, 14 if "字母" in col or "名次" in col else 20)
    ws.row_dimensions[1].height = 34
    ws.freeze_panes = "B2"


def main():
    note = pd.DataFrame({"說明": [
        "來源：MannWhitney_兩兩比較/MannWhitney_k3.xlsx、MannWhitney_k4.xlsx（Holm 校正後 p 值、Cliff's δ）",
        "排序依據（連續變數）：各群對其他每群的 Cliff's δ 取平均（dominance 分數），分數越高排越前 = 該變數數值越高",
        "排序依據（性別）：男性比例，越高排越前",
        "排名寫法：相鄰兩群 Holm p < .05 用「>」；不顯著用「≈」",
        "字母：共用同一個字母的群彼此差異不顯著（也涵蓋非相鄰的配對，例如 群1 > 群2 > 群3 但 群1 vs 群3 不顯著）",
        "紅底：該變數有不顯著的配對；名次/字母欄紅底 = 該群至少涉及一個不顯著配對",
        "注意：分數高 = 數值高，不代表「較好」（例如 BSRS、GDS、椅子起站時間、眼動時間是越高越差）",
        "群是由 PC1、PC2 分出，眼動與認知變數的差異部分來自分群方法本身，p 值宜作描述用",
    ]})
    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        note.to_excel(w, sheet_name="說明", index=False)
        w.sheets["說明"].column_dimensions["A"].width = 110
        for K in (3, 4):
            df, full = rank_k(K)
            ws = w.book.create_sheet(f"k{K}排名")
            write_sheet(ws, df.copy(), full)
            print(f"\n===== k = {K} =====  ({', '.join(full.values())})")
            for _, r in df.iterrows():
                flag = "  ← 不顯著: " + r["不顯著配對（Holm p）"] if r["不顯著配對數"] else ""
                print(f"{r['特徵']:<14}{r['排名（高→低）']}{flag}")
    print(f"\n已輸出：{OUT}")


if __name__ == "__main__":
    main()
