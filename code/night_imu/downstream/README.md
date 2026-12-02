# downstream

下游任务独立包；预训练只提供 `encoder.pt`，这里不 import `pretrain.train`。

## 两种 mode

| mode | 输入/头 | 用途 |
|---|---|---|
| `baseline6` | 六轴 IMU（+重力/valid 共 10 通道）→ encoder → 10 类多标签 | 工业六轴基线 |
| `split_lr` | encoder frame/global → 21 类 boundary + left/right 10 类 | 左右区分的姿态模块 |

两种 mode 默认共用同一个 `tcn_v4` encoder，只改下游头/标签，避免把“任务差异”和“backbone 差异”混在一起。

## 命令

```bat
cd code

:: 只读审计标注
python -m night_imu.downstream audit-annotations --config configs/downstream_v1.json

:: 清洗 + 构建 npy
python -m night_imu.downstream build --config configs/downstream_v1.json

:: 审计 npy
python -m night_imu.downstream audit --config configs/downstream_v1.json

:: 训练：mode 由命令选择
python -m night_imu.downstream train --config configs/downstream_v1.json --mode baseline6
python -m night_imu.downstream train --config configs/downstream_v1.json --mode split_lr

:: smoke
python -m night_imu.downstream train --config configs/downstream_v1.json --mode baseline6 --smoke --cpu

:: 汇总两个 mode 的 best/test（最小消融）
python -m night_imu.downstream compare --config configs/downstream_v1.json
```

## 数据

- 真值：`data/annot/20261105_103008/labels_txt/*.txt`；
- 清洗后：`artifacts/downstream_v1/`：
  - `windows.npy [N,120,6]`、`masks.npy [N,120]`
  - `labels_whole/left/right.npy [N,10]`
  - `side_mask.npy [N,2]`、`boundary_bin.npy [N]`、`is_split.npy [N]`
  - `meta.csv`、`label_names.json`、`audit.json`、`clean_report.csv`
- split：`configs/downstream_split_v1.json`，必须 video-level，不能按窗随机。

## 产物

`artifacts/downstream_runs/{baseline6,split_lr}/`：
`best.pt`、`best.json`、`test.json`、`train_log.jsonl`、`config.json`。

## 单窗推理（infer，2026-11-26）

给一个标注 txt + 一个下游 checkpoint，直接从 **原始会话表按 txt 行号** 重建窗口推理，
**不依赖任何 npy**（不需要先 `build`；新标注的 txt 也能直接推）：

```bat
cd code
python -m night_imu.downstream infer ^
  --run-config ..\posttrain\runs\cv_five_v6\baseline_five_v6\0007\baseline6\config.json ^
  --txt ..\data\annot\20261105_103008\labels_txt\win_000732.txt ^
  [--data-csv <原始会话CSV>] [--checkpoint <best.pt>] [--device cpu|cuda] [--out <结果json>]
```

- 窗口重建与训练侧 `data/downstream.py::extract_window` 完全同口径（首点进槽 0、`round(Δt/16.667ms)` 递推、缺失 NaN）；
- 9 通道（v6，`channels.build_input_np`）与 10 通道历史口径（v4/v5，`channels.build_input_np_legacy10`）自动按 `mode_cfg.in_ch` 分支；
- 归一化用**该 checkpoint 自己的 stats**（`config.stats_path` → `<data_dir>/stats.json`）；
- 输出 JSON：`ok / run / txt / window(含 checks) / prediction(probs,topk) / warnings / env`；失败时 `ok=false + stage`。
- 底层：`infer.run_inference()`（torch 侧）；GUI ④页通过子进程调用它（GUI 运行环境无 torch）。

## 产物发现（registry）

`downstream/registry.py` 是纯只读扫描器（无 torch），供 ④推理页/⑤训练日志页与脚本共用：
`discover_models()`（`posttrain/runs/**/<mode>/config.json` + `artifacts/downstream_runs/*` 中带 `best.pt` 的 checkpoint）、
`discover_histories()`（预训练/下游 CV/单跑/legacy/ML 日志归一化）、`load_txt_meta()`/`media_path_for_txt()`
（txt → 标注工程/原表，index_meta 缺失时扫描 `data/nov/**` 候选并要求用户确认）。产物目录约定见
`tools/滑窗标注/README.md`。
