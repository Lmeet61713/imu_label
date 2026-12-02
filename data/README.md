# data/

放九轴 IMU 会话表、视频与标注工程。此目录**不能删**——工具靠它定位项目根。

- 会话表 CSV：列为 `t_ms, ax, ay, az, gx, gy, gz, mx, my, mz`（60 Hz）。
- 标注工程：`data/annot/<工程名>/`，内含 `windows_index.csv`、`index_meta.json`、`labels_txt/win_*.txt`、`video/win_*.mp4`。
- 大文件已被 `.gitignore` 排除，请勿提交到 GitHub。
