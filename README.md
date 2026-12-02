# 九轴 IMU 犬类运动状态识别 — 滑窗标注与推理工具

面向九轴 IMU（加速度计 / 陀螺仪 / 磁力计）时序数据的滑窗标注 GUI 与模型推理工具。
本仓库**只含源码与配置**，不含数据、视频、模型权重与训练产物，可直接 `git init` 后推送 GitHub。

## 目录结构

| 路径 | 内容 |
|---|---|
| `tools/滑窗标注/` | PySide6 五页 GUI：① 数据/视频 ② 切分报告 ③ 标注 ④ 模型推理 ⑤ 训练日志 |
| `code/night_imu/` | 推理依赖库（registry / infer / deployed / data / preprocess / labels 等） |
| `code/configs/` | 预训练与下游训练配置（JSON） |
| `code/tests/` | 单元测试 |
| `data/` | 放九轴会话表、视频与标注工程（见 `data/README.md`） |
| `dist/` | 放部署权重包（见 `dist/README.md`） |
| `posttrain/` `artifacts/` | 训练产物目录占位 |

> **不要把 `data/` 占位目录删掉**：`tools/滑窗标注/config.py` 从工具目录逐级向上查找带 `data/` 的目录来推断项目根，删掉后 `CODE_DIR` / `DATA_DIR` 会解析错误。

## 环境

Python 3.10+，依赖见 `requirements.txt`：

```bash
pip install -r requirements.txt
```

④ 页推理在**子进程**中执行（GUI 进程本身不需要 torch）。若 GUI 解释器与推理解释器不同，用环境变量指定带 torch 的解释器：

```bash
set NIGHT_IMU_PY=C:\path\to\your\python.exe    # Windows
export NIGHT_IMU_PY=/path/to/your/python           # Linux / macOS
```

也可在 ④ 页「推理环境」里手动选择。`ffmpeg` 需单独安装并加入 PATH（② 页切片用，支持 `h264_nvenc` 时走 CUDA）。

## 启动

**必须在本仓库根目录执行**：

```bash
python tools/滑窗标注/main.py
python tools/滑窗标注/main.py --tab 3      # 直接打开 ④ 模型推理页
python tools/滑窗标注/selfcheck.py         # 自测
```

Windows 下可用 `pythonw tools\滑窗标注\main.py` 无控制台启动。

## 数据与模型放哪里

- **数据**：把九轴会话表（列 `t_ms, ax, ay, az, gx, gy, gz, mx, my, mz`）放到 `data/` 下，标注工程放在 `data/annot/<工程名>/`。用 ① 页选数据 + 视频，② 页生成 `windows_index.csv` / `index_meta.json` / `labels_txt/win_*.txt`。
- **训练权重**：放到 `posttrain/runs/<...>/baseline6/` 或 `artifacts/downstream_runs/<...>/`，④ 页会自动发现。
- **部署权重**：放到 `dist/<包名>/weights/`（需含 `registry.json`），④ 页会自动列出 5 个槽位（DL `best.pt` / ML `random_forest.joblib`）。

以上三类都不随仓库分发，`.gitignore` 已排除。

## ④ 页推理怎么找到九轴数据

`win_*.txt` **不含传感器数值**，只存 `row_start` / `row_end` 等行号与标签。推理时：

```
win_*.txt 的行号  →  同工程 index_meta.json 的 data.path  →  原表 CSV
                →  extract_window 按行号切 120 行  →  9 通道归一化  →  predict()
```

批量模式下**一个 txt 文件夹共用一张原表**（`batch_infer.py` 只在循环外 `read_session` 一次），每个 txt 用自己的行号切窗。若 `index_meta.json` 丢失或原表被移走，用 ④ 页「改选原始 CSV…」手动指定——注意必须是生成 txt 时用的同一张表，否则行号会静默切错时间段。

## 说明

- 工具只读原始数据与权重，不写回大表、不复制权重；推理结果写入 `<工程>/batch_infer/`。
- 详细功能、参数与常见问题见 `tools/滑窗标注/README.md`。
- LICENSE / 数据使用许可请按实际项目要求自行补充。
