"""
13 個連續特徵（原始數值，不取 log）＋ 性別，共 14 個特徵做 PCA。

特徵：
  年紀；性別（男=1，女=0）
  認知：定向、數字串、記憶力、反向數字串、文字、解謎總分
  眼動：總體固視時間、平均固視時間、較長固視點(300–1000ms)、固視點數量
  體能：校正後最大握力
  身體活動：IPAQ_TOTAL MET

前處理（同 pca_13features_nolog.py）：
  - 全部使用原始數值，不取 log
  - 無效的 0 → 缺值：握力 = 0（未測量）、IPAQ MET = 0 且未填問卷、眼動紀錄失敗（固視時間 = 0）
  - 性別缺值者排除
  - z-score 標準化；complete case

注意：性別為二元變數，放入 PCA 時通常會自成一個主成分，詳見輸出的 loadings。

不改動 pca_13features.py，只覆寫其設定後執行。
輸出（PCA_1122/pca_output_14features_with_sex/）：
  pca_result.xlsx、pca_scree.png、pca_scores_PC1_PC2.png、pca_loadings_heatmap.png
"""
import pandas as pd

import pca_13features as base

SEX_COL = "性別(男=1)"

# 全部不取 log，名稱去掉 log_ 前綴
base.FEATURE_SPEC = {src: (name.removeprefix("log_"), False) for src, (name, _) in base.FEATURE_SPEC.items()}
_names = [name for name, _ in base.FEATURE_SPEC.values()]
base.FEATURES = [_names[0], SEX_COL, *_names[1:]]          # 年紀之後放性別
base.OUT_DIR = base.base.BASE_DIR / "pca_output_14features_with_sex"

_original_load = base.load_data


def load_data_with_sex() -> pd.DataFrame:
    df = _original_load()
    raw = pd.read_excel(base.base.DATA_PATH, usecols=["編號", "性別"])
    df.insert(2, SEX_COL, raw["性別"].map({"男": 1, "女": 0}).to_numpy())  # 與原始資料逐列對應
    print(f"性別：男 {int((df[SEX_COL] == 1).sum())}、女 {int((df[SEX_COL] == 0).sum())}、"
          f"缺值 {int(df[SEX_COL].isna().sum())}")
    return df


base.load_data = load_data_with_sex

if __name__ == "__main__":
    base.main()
