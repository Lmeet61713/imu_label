# dist/

放**部署权重包**，④ 页会自动扫描 `dist/*/weights/registry.json` 并列出槽位：

| 槽位 | 权重 | 说明 |
|---|---|---|
| `dl_4class` / `dl_5class` / `dl_5class_r0` | `best.pt` | 深度学习（TCN） |
| `ml_4class` / `ml_5class` | `random_forest.joblib` + `prep.json` | 传统机器学习（81 维特征 + predict_proba，固定 CPU） |

权重文件（`.pt` / `.joblib`）已被 `.gitignore` 排除，请自行放置或从发布页下载，不要提交到 GitHub。
