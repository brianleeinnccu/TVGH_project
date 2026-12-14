"""
13 個連續變數 PCA，不取 log（全部使用原始數值）。獨立程式，不依賴 pca_13features.py。

特徵：
  人口學   : 年紀
  認知     : 定向_總分、數字串_總分、記憶力_總分、反向數字串_總分、文字_總分、解謎_總分
  眼動     : 總體固視時間(秒)、平均固視時間(秒)、較長固視點數量(300-1000ms)、固視點數量
  體能     : 校正後最大握力
  身體活動 : IPAQ_TOTAL MET

缺值原則：測驗為 0 一律保留為 0，只有「真的沒有資料」才當缺值：
  - 文字（「無資料」「沒收到問卷」「-nan(ind)」等）或空白 → 缺值
  - 校正後最大握力 = 0：沒有校正握力值（握力最高值同為 0 或空白，未測量）→ 缺值
  - 總體固視時間 = 0：眼動紀錄失敗（固視點數量同為 0），四個眼動變數一併設為缺值
  - IPAQ_TOTAL MET = 0 且 IPAQ_分級空白：未填問卷 → 缺值；有填問卷的 0 保留
  - 認知 6 項總分 = 0：保留為 0 分
標準化（z-score）後做 PCA；只納入 13 個特徵皆不缺值者（complete case）。
七群（決策樹流程圖）只用於圖表上色與各群比較，不作為特徵。

輸出（PCA_1122/pca_output_13features_nolog_1125/）：
  pca_result.xlsx、pca_scree.png、pca_scores_PC1_PC2.png、pca_loadings_heatmap.png
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import pca_cog_read_eye_including_sex as base

OUT_DIR = base.BASE_DIR / "pca_output_13features_nolog_1125"

# 原始欄位 -> 特徵名稱
FEATURE_SPEC = {
    "年紀": "年紀",
    "定向_總分": "cog_定向",
    "數字串_總分": "cog_數字串",
    "記憶力_總分": "cog_記憶力",
    "反向數字串_總分": "cog_反向數字串",
    "文字_總分": "cog_文字",
    "解謎_總分": "cog_解謎",
    "總體固視時間(秒)": "總體固視時間",
    "平均固視時間(秒)": "平均固視時間",
    "較長固視點數量 ( 300-1000 ms )": "長固視點300-1000ms",
    "固視點數量": "固視點數量",
    "校正後最大握力": "校正後最大握力",
    "IPAQ_TOTAL MET": "IPAQ_MET",
}
FEATURES = list(FEATURE_SPEC.values())
EYE_COLS = ["總體固視時間(秒)", "平均固視時間(秒)", "較長固視點數量 ( 300-1000 ms )", "固視點數量"]


def load_data() -> pd.DataFrame:
    raw = pd.read_excel(base.DATA_PATH)
    num = {c: pd.to_numeric(raw[c], errors="coerce") for c in FEATURE_SPEC}

    # 只有「真的沒有資料」的 0 才設為缺值
    grip_missing = num["校正後最大握力"] == 0
    num["校正後最大握力"] = num["校正後最大握力"].mask(grip_missing)
    eye_fail = num["總體固視時間(秒)"] == 0
    for c in EYE_COLS:
        num[c] = num[c].mask(eye_fail)
    met_missing = (num["IPAQ_TOTAL MET"] == 0) & raw["IPAQ_分級"].isna()
    num["IPAQ_TOTAL MET"] = num["IPAQ_TOTAL MET"].mask(met_missing)

    df = pd.DataFrame({"編號": raw["編號"]})
    for src, name in FEATURE_SPEC.items():
        df[name] = num[src]

    n = lambda c: pd.to_numeric(raw[c], errors="coerce")
    df["七群分類"] = [base.classify_tree(a, l, f, r) for a, l, f, r in zip(
        n("年紀"), n("較長固視點數量 ( 1000 ms以上 )"), n("總體固視時間(秒)"), n("總體閱讀時間(秒)"))]
    df["七群分類"] = df["七群分類"].fillna(base.UNCLASSIFIED)

    cog = [c for c in FEATURES if c.startswith("cog_")]
    print(f"0 → 缺值：握力未測 {int(grip_missing.sum())} 筆、眼動紀錄失敗 {int(eye_fail.sum())} 筆、"
          f"IPAQ 未填問卷 {int(met_missing.sum())} 筆")
    print(f"保留為 0：IPAQ 有填問卷的 0 {int(((n('IPAQ_TOTAL MET') == 0) & raw['IPAQ_分級'].notna()).sum())} 筆、"
          f"認知 0 分 " + "、".join(f"{c.removeprefix('cog_')} {int((df[c] == 0).sum())}" for c in cog))
    return df


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = load_data()

    data = df.dropna(subset=FEATURES).reset_index(drop=True)
    missing = df[FEATURES].isna().sum()
    print(f"總筆數: {len(df)}，13 個特徵完整納入 PCA: {len(data)} 人")
    print("各特徵缺值數：")
    print(missing[missing > 0].to_string())

    X = StandardScaler().fit_transform(data[FEATURES])
    pca = PCA()
    pc = pca.fit_transform(X)
    pc_names = [f"PC{i}" for i in range(1, pc.shape[1] + 1)]
    evr = pca.explained_variance_ratio_

    variance = pd.DataFrame({"PC": pc_names, "特徵值": pca.explained_variance_,
                             "解釋變異比例": evr, "累積解釋變異比例": np.cumsum(evr)})
    # loadings = 特徵向量 × sqrt(特徵值)，即標準化變數與 PC 的相關
    loadings = pd.DataFrame(pca.components_.T * np.sqrt(pca.explained_variance_),
                            index=FEATURES, columns=pc_names)
    components = pd.DataFrame(pca.components_.T, index=FEATURES, columns=pc_names)

    scores = pd.concat([data[["編號", "七群分類"] + FEATURES],
                        pd.DataFrame(pc, columns=pc_names)], axis=1)
    order = base.TYPE_ORDER + [base.UNCLASSIFIED]
    cluster_pc = (scores.groupby("七群分類")[pc_names[:4]]
                  .agg(["mean", "std", "count"]).reindex(order).dropna(how="all"))
    cluster_feat = scores.groupby("七群分類")[FEATURES].mean().reindex(order).dropna(how="all")

    with pd.ExcelWriter(OUT_DIR / "pca_result.xlsx") as w:
        variance.to_excel(w, sheet_name="解釋變異量", index=False)
        loadings.to_excel(w, sheet_name="Loadings(相關)")
        components.to_excel(w, sheet_name="特徵向量")
        data[FEATURES].corr().to_excel(w, sheet_name="變數相關矩陣")
        scores.to_excel(w, sheet_name="PC分數", index=False)
        cluster_pc.to_excel(w, sheet_name="各群PC平均")
        cluster_feat.to_excel(w, sheet_name="各群原始變數平均")

    base.plot_scree(evr, OUT_DIR / "pca_scree.png")
    base.plot_scores(scores, evr, OUT_DIR / "pca_scores_PC1_PC2.png")
    base.plot_loadings(loadings, OUT_DIR / "pca_loadings_heatmap.png")

    pd.set_option("display.width", 200)
    print("\n解釋變異量：")
    print(variance.round(3).to_string(index=False))
    print("\nLoadings (PC1–PC4)：")
    print(loadings[pc_names[:4]].round(3))
    print("\n各群 PC 平均 (PC1–PC4)：")
    print(scores.groupby("七群分類")[pc_names[:4]].mean().reindex(order).dropna(how="all").round(3))
    print(f"\n輸出資料夾: {OUT_DIR}")


if __name__ == "__main__":
    main()
