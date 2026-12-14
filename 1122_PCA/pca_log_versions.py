"""
為網頁中的 5 個 PCA 模型產生「右偏變數取 log1p」的版本，以便與原始值版本比較。

取 log 的變數（右偏的時間／次數／活動量）：
  總體閱讀時間、總體固視時間、平均固視時間、較長固視點(300-1000ms)、固視點數量、IPAQ_TOTAL MET
不取 log：年紀、性別、教育年數、認知總分、握力

模型                              原始值版本（既有）                 取 log 版本
1. 13 個連續特徵                  pca_output_13features_nolog        pca_output_13features（既有，由 pca_13features.py 產生）
2. 13 個連續特徵 ＋ 性別          pca_output_14features_with_sex     pca_output_14features_with_sex_log
3. age+sex+education+cog+read     pca_output_cog_read_eye            pca_output_cog_read_eye_log
4. Male（同 3，移除性別）         pca_output_by_sex/male             pca_output_by_sex_log/male
5. Female（同 3，移除性別）       pca_output_by_sex/female           pca_output_by_sex_log/female

除了取 log 之外，前處理與原始值版本完全相同（模型 3–5 原本未處理無效 0，此處也不處理，只改 log）。
不改動任何既有程式。
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import pca_13features as m13                      # 13 特徵（預設即為 log 版設定）
import pca_cog_read_eye_including_sex as mcog     # age/sex/education/cog/read

BASE_DIR = mcog.BASE_DIR
ORDER = mcog.TYPE_ORDER + [mcog.UNCLASSIFIED]


def run_pca(data: pd.DataFrame, features: list[str], out_dir, label: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = data.dropna(subset=features).reset_index(drop=True)
    X = StandardScaler().fit_transform(data[features])
    pca = PCA()
    pc = pca.fit_transform(X)
    pc_names = [f"PC{i}" for i in range(1, pc.shape[1] + 1)]
    evr = pca.explained_variance_ratio_

    variance = pd.DataFrame({"PC": pc_names, "特徵值": pca.explained_variance_,
                             "解釋變異比例": evr, "累積解釋變異比例": np.cumsum(evr)})
    loadings = pd.DataFrame(pca.components_.T * np.sqrt(pca.explained_variance_),
                            index=features, columns=pc_names)
    components = pd.DataFrame(pca.components_.T, index=features, columns=pc_names)
    scores = pd.concat([data[["編號", "七群分類"] + features], pd.DataFrame(pc, columns=pc_names)], axis=1)
    cluster_pc = (scores.groupby("七群分類")[pc_names[:4]]
                  .agg(["mean", "std", "count"]).reindex(ORDER).dropna(how="all"))
    cluster_feat = scores.groupby("七群分類")[features].mean().reindex(ORDER).dropna(how="all")

    with pd.ExcelWriter(out_dir / "pca_result.xlsx") as w:
        pd.DataFrame({"特徵": features, "取 log1p": ["是" if f.startswith("log_") else "否" for f in features]}) \
            .to_excel(w, sheet_name="特徵與前處理", index=False)
        variance.to_excel(w, sheet_name="解釋變異量", index=False)
        loadings.to_excel(w, sheet_name="Loadings(相關)")
        components.to_excel(w, sheet_name="特徵向量")
        data[features].corr().to_excel(w, sheet_name="變數相關矩陣")
        scores.to_excel(w, sheet_name="PC分數", index=False)
        cluster_pc.to_excel(w, sheet_name="各群PC平均")
        cluster_feat.to_excel(w, sheet_name="各群特徵平均")

    mcog.plot_scree(evr, out_dir / "pca_scree.png")
    mcog.plot_scores(scores, evr, out_dir / "pca_scores_PC1_PC2.png")
    mcog.plot_loadings(loadings, out_dir / "pca_loadings_heatmap.png")
    print(f"[{label}] n={len(data)}，PC1–PC3 = "
          + "、".join(f"{v*100:.1f}%" for v in evr[:3]) + f"（累積 {evr[:3].sum()*100:.1f}%）→ {out_dir.name}")


def main() -> None:
    # ---- 模型 2：13 特徵（log）＋ 性別
    df13 = m13.load_data()                                   # 已含 log 與無效 0 處理
    raw = pd.read_excel(mcog.DATA_PATH, usecols=["性別"])
    df13.insert(2, "性別(男=1)", raw["性別"].map({"男": 1, "女": 0}).to_numpy())
    f14 = [m13.FEATURES[0], "性別(男=1)", *m13.FEATURES[1:]]
    run_pca(df13, f14, BASE_DIR / "pca_output_14features_with_sex_log", "13 特徵＋性別（log）")

    # ---- 模型 3–5：age/sex/education/cog/read，閱讀眼動取 log
    dfc = mcog.load_data()
    rename = {"read_總體閱讀時間": "log_總體閱讀時間", "read_固視點數量": "log_固視點數量"}
    for old, new in rename.items():
        dfc[new] = np.log1p(dfc.pop(old))
    fc = [rename.get(f, f) for f in mcog.FEATURES]
    run_pca(dfc, fc, BASE_DIR / "pca_output_cog_read_eye_log", "age+sex+edu+cog+read（log）")

    fs = [f for f in fc if f != "sex"]
    run_pca(dfc[dfc["sex"] == 1], fs, BASE_DIR / "pca_output_by_sex_log" / "male", "Male（log）")
    run_pca(dfc[dfc["sex"] == 0], fs, BASE_DIR / "pca_output_by_sex_log" / "female", "Female（log）")


if __name__ == "__main__":
    main()
