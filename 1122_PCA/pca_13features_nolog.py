"""
與 pca_13features.py 相同的 13 個特徵與前處理，但「不取 log」，全部使用原始數值。
（無效的 0 → 缺值：握力未測量、IPAQ 未施測、眼動紀錄失敗，這部分維持不變）

不改動 pca_13features.py，只覆寫其特徵設定與輸出資料夾後執行。

輸出（PCA_1122/pca_output_13features_nolog/）：
  pca_result.xlsx、pca_scree.png、pca_scores_PC1_PC2.png、pca_loadings_heatmap.png
"""
import pca_13features as base

# 全部改為不取 log，名稱去掉 log_ 前綴
base.FEATURE_SPEC = {src: (name.removeprefix("log_"), False) for src, (name, _) in base.FEATURE_SPEC.items()}
base.FEATURES = [name for name, _ in base.FEATURE_SPEC.values()]
base.OUT_DIR = base.base.BASE_DIR / "pca_output_13features_nolog"

if __name__ == "__main__":
    base.main()
