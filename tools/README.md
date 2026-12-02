# tools —— 本地工具

与模型训练解耦的两个工具，**都从项目根目录运行**（内部会自动向上查找 `data/` 定位项目根）。

## 滑窗标注（`tools/滑窗标注/`）

PySide6 五页 GUI：① 选数据/视频 → ② 生成切分报告（窗口索引）→ ③ 逐窗标注
→ **④ 模型推理**（选一个 labels_txt，按行号回原表重建窗口并推理）→ **⑤ 训练日志**（历史 R²/F1 日志）。
标签写索引与 `labels_txt/*.txt`，不写回大表；④⑤ 只读项目产物，不复制权重。
④ 的推理在 DL2027 子进程执行（GUI 的 anaconda 环境没有 torch），详见 [滑窗标注/README.md](滑窗标注/README.md)。

```bat
:: 启动 GUI
python tools\滑窗标注\main.py

:: ④⑤ 页离屏自测/截图
set QT_QPA_PLATFORM=offscreen
python tools\滑窗标注\selfcheck_pages.py --shots %TEMP%\preview

:: 命令行推理（DL2027）
cd code
python -m night_imu.downstream infer ^
  --run-config ..\posttrain\runs\cv_five_v6\baseline_five_v6\0007\baseline6\config.json ^
  --txt ..\data\annot\20261105_103008\labels_txt\win_000732.txt --out %TEMP%\infer.json

:: 只建索引（无 GUI）
python tools\滑窗标注\build_index.py ^
  --data "data\nov\03_annotate_20261105\20261105_103008.csv" ^
  --videos "data/video" ^
  --out "data\annot\20261105_103008" --window 2 --stride 1

:: 自测
python tools\滑窗标注\selfcheck.py
```

②页的「切此范围 2 秒片」会调用 `tools\批量切片_gui.bat`，再由 `slice_range.py` 用
CUDA/NVENC 切片（失败自动回退 CPU）。详见 [滑窗标注/README.md](滑窗标注/README.md)。

## 数据整理（`tools/数据整理/`）

```bat
:: 原始 19 列导出 → 规范会话表
python tools\数据整理\ingest_export.py ^
  --src "data\最原始的数据\868264078432351_毫秒级数据(2).csv" ^
  --out "data\nov\01_pretrain_normal\20261117_090216.csv" ^
  --imei 868264078432351

:: 重建合并表 + 一致性校验
python tools\数据整理\rebuild_merged.py

:: 台账/分段/窗数审计（只读）
python tools\数据整理\audit_pretrain.py
```

详见 [数据整理/README.md](数据整理/README.md)。

## 文件

| 文件 | 作用 |
|---|---|
| `启动滑窗标注.exe` | 找 `pythonw.exe` 并拉起 `滑窗标注\main.py`，双击即用 |
| `批量切片_gui.bat` | GUI ②页按钮调用的切片控制台入口（也可手动跑） |
