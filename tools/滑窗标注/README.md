# 滑窗标注 v6（5 页：数据 · 切分 · 标注 · 推理 · 训练日志）

通用滑窗标注工具：**一个九轴数据文件 + 一个视频文件夹** → 生成切分报告（索引表）→ 逐窗标注。
标签写 `windows_index.csv` 与 `labels_txt/*.txt`（唯一训练真值），不写回大表、不生成 npy；
④ 模型推理页直接读 `labels_txt` 的单窗行号在原表上重建窗口；⑤ 训练日志页只读扫描训练产物。

## 快速开始

```bat
:: GUI（① 数据/视频 ② 切分报告 ③ 标注 ④ 模型推理 ⑤ 训练日志）
python tools\滑窗标注\main.py

:: 只建索引（无 GUI）
python tools\滑窗标注\build_index.py ^
  --data "data\nov\01_pretrain_normal\20261105_103008.csv" ^
  --videos "data\video" ^
  --out "data\annot\20261105_103008" --window 2 --stride 1

:: 校验
python tools\滑窗标注\build_index.py --check-only --out "data\annot\20261105_103008"

:: 自测 / GUI 冒烟
python tools\滑窗标注\selfcheck.py
set QT_QPA_PLATFORM=offscreen
python tools\滑窗标注\main.py --smoke
```

## 切分口径

- 窗口 `[S, S+N)`，`S` **对齐整秒**（首点 `16:00:00.076` → `S=16:00:00.000`），`N` 默认 2 秒；
- 步长 `M` 默认 1 秒（= 60 个名义采样点）；
- 窗口必须**完整落在同一段视频**内（视频起点取文件名 14 位时间，时长 ffprobe；可 `video_starts.csv` 覆盖）；
- 每个 S 从大表取 `S <= t < S+N` 的连续行，得到 `row_start/row_end`；
- **采样点 < 100 的窗直接剔除**（`MIN_SAMPLES_PER_WINDOW=100`），空窗只计数；
- **缺失只检测不补**：按时间差 `d=max(1, round(dt/16.67ms))` 塞槽，`d>1` 记缺失；`n_missing` / `quality`（ok 0、pad 1–4、short ≥5）只写报告供筛选，mask 由模型侧按原始时间戳自己补；
- 重叠视频按 S 去重，归给起点更早的视频并记 `overlap`。


## GPU 加速（默认开）

切片走 **CUDA 硬解 4K HEVC 10-bit → scale_cuda（转 yuv420p + 缩放）→ h264_nvenc**；
NVENC/CUDA 不可用或命令失败时自动回退 CPU `libx264`。②页有「GPU 加速（NVENC）」勾选框。

- 实测（RTX 3070 Ti Laptop，4K60 HEVC 10-bit 源，2 秒 1080p 片）：**约 1.1 s/片**；
  2,165 片 ≈ **40 分钟**；CPU `libx264` 约 5 s/片 ≈ 3 小时（旧的 12.7 s/片估算作废）。
- **锁频必须同时锁 SM 和显存**：切片前 `nvidia-smi -i 0 -lgc <max>,<max> -lmc <max>`，结束 `-rgc -rmc`。
  只锁 SM（旧的 `-lgc 1000,1785`）时，空闲显卡会停在 **P5（SM 1005 / 显存 810MHz）**，实测 **3.9 s/片**；
  完全不锁（空闲 P8 = SM 210 / 显存 405MHz）会到 **8–9 s/片**——这就是“GPU 没加速”的根因。
  两个都锁后 GPU 进 **P0（1785 / 7001MHz）**，回到 **1.1 s/片**（40 片实测 1.13 s/片，43–45°C，约 46W）。
- 锁频需要**管理员**；失败时 `slice_last.log` 会写明原因和建议命令，切片仍可用但会慢 4–9 倍（急可加 `--cpu`）。
- **解码路径有探针**：每批先用 1 秒探针片实测，优先显式 `hevc_cuvid`（NVDEC，失败会硬报错，不会静默退回 CPU 软解），其次 `-hwaccel cuda`，都不可用才 CPU；日志会打印 `解码探针` 和 `解码 cuvid/cuda`。
- **进度窗口**：切片时自动弹出 `progress_window.py`，实时显示完成数/总数、平均 s/片、ETA、GPU SM/显存/video 时钟、解码器；数据源是 `slice_progress.json`，关掉窗口不影响切片（`--no-monitor` 可关）。
- 每次切片写 `<输出目录>/slice_last.log`，GUI 结束回读最后两行（含平均 s/片）；每 10 片会打印一次实时 SM/显存时钟。
- 标注页打开/切换窗口后小视频**自动播放并循环**；打标签不会打断播放。
- 0009 是带 rotation（-90°）的竖屏源；切片保留旋转元数据，播放器已开 `CAP_PROP_ORIENTATION_AUTO` 自动转正。


## 批量切片（②页按钮 → 控制台）

②页点「切此范围 2 秒片」会打开一个控制台窗口，运行 **`tools/批量切片_gui.bat`**（内部调
`slice_range.py`），同时主窗口最小化，减少远程桌面/GameViewer 对 GUI 画面的捕获和 NVENC 争用；
控制台结束后自动恢复主窗口。

```bat
:: 按钮实际执行的就是这条（也可在终端直接跑）：
python tools\滑窗标注\slice_range.py --out data\annot\20261105_103008 --start 0 --count 2165
:: 强制 CPU（NVENC 被远程占用时更稳）
python tools\滑窗标注\slice_range.py --out ... --start 0 --count 2165 --cpu
```

脚本会打印 `GPU：{'sessions': 1, ...}`；`sessions > 0` 说明有别的程序（常见是远程桌面/录屏）
也占着 NVENC。锁 SM+显存后切片仍能到约 1.1 s/片；若明显变慢，先断开远程再跑，或加 `--cpu`（约 5 s/片）。

## 标注界面（可视化进度 + 自动循环播放）

- 顶部：标题 + `已标 x / 2165` 进度胶囊，保存/切片状态会短暂提示；
- 视频卡：`win` 号、时间范围、质量徽标（满点/缺 N，绿/黄/红）、行区间与标签；切窗自动播放并循环；
- 控制条：◀ 上一窗 / ▶ 播放·⏸ 暂停 / 下一窗 ▶ / 跳到未标（带剩余数）/ 窗号跳转 / 0.5–2× 倍速 / 循环开关；
- **时间轴**（替代原日志位置）：2 秒片段单游标，拖动或 `◀ 0.1s`/`0.1s ▶` 按 **0.1 s（6 帧）** 步进，Shift 逐帧，滚轮 ±0.1 s；游标把片段分成左右两段，**点左/右半区循环播放对应段**（「整段播放」恢复全片）；每个窗的游标位置存 `timeline_splits.json`，切窗/重启还原；快捷键 `Ctrl+←/→`、`Ctrl+Shift+←/→`；
- 进度卡：大号百分比 + 进度条 + 已标/未标 + 三层各自计数（静态蓝 / 动态橙 / 定制紫）+ 当前视频进度；
- 右侧三层标签按钮按层着色（选中填充该层颜色），带快捷键数字；
- **整窗标签与分段可视化**：定制组下方显示 `当前标签为：走 | 跳`；时间轴下方 `整窗（按占比）` 概率条始终显示，分帧时另有左/右段的彩色标签条；打标/拖游标实时刷新；
- ② 切分报告页：顶部同样有进度条，已标行浅绿底、质量列按 ok/pad/short 着色，双击行跳到该窗；
- 主题在 `ui_theme.py`（浅灰蓝背景、白色圆角卡片、蓝色主色、统一表头/滚动条/按钮）。

## 三层标签

层内**不再互斥**（可多选，如「趴着+摇头晃脑」）；层间也共存；每个窗每层可选多个标签。

| 层 | 标签 | 快捷键 |
|---|---|---|
| 静态 `static` | 站 / 侧躺 / 坐 | `1` `2` `3` |
| 动态 `dynamic` | 走 / 跑 / 跳 | `4` `5` `6` |
| 定制 `custom` | 嗅/进食 / 后退站立 / 趴着 / 摇头晃脑 | `7` `8` `9` `0` |

`Esc`/`Backspace` 清空按钮与快捷键已移除（省空间）；**再点同一个标签即可取消**。

### 窗口标签与占比（0.9 / 0.1）

- 标签只存“是什么”（`soft_labels.json` v3，层内可多标签），窗口分布按**左右时长占比**推导：
  - 整窗：选中标签（可多个）均分 0.9，其余 0.1；
  - 分帧：左/右各按 `0.9 × 时长占比`（同段多标签再均分），其余 0.1 由所有未选标签均分；
  - 例：左「走」60%、右「跳」40% → 走 0.54、跳 0.36、其余 8 个各 0.0125；
  - 层内多选例：整窗「趴着+摇头晃脑」→ 各 0.45、其余 0.0125；
  - **分帧时左右各一个下拉（单标签）**，互不影响、可相同；整窗模式仍可同层多选；
- 分帧位置存 `split`；左右都标且标签不同才算过渡；索引里的主导标签仍只在两段一致时写；
- **分帧标注（左右）** 默认不勾选（整窗）；勾选后出现 **左段/右段两个独立容器**（各一个下拉，互不影响、可相同），**拖时间轴会自动切到分帧**；
- **每窗 txt（labelimg 式）**：打标/改分界后 300 ms 自动写 `labels_txt/win_XXXXXX.txt`（覆盖去重），一个窗一个文件，训练直接读；**不做批量导出**，只有标注过的窗才有 txt。

### 时序顺序与训练目标（不做 120 帧输出）

软标签不带顺序，顺序由 `split` + 左/右标签给出。训练接口是每个窗口的 txt：

```text
win_id=1
row_start=14456
row_end=14575
mode=split
split=84
left=走
right=跳
window_label=走 | 跳
has_boundary=1
boundary_class=84
p_走=0.6300
p_跳=0.2700
...
```

- 整窗：`has_boundary=0`、`boundary_class=120`（Null），`window_label` 是单动作/多标签；
- 分帧：`boundary_class` 是 0..119 的位置，`left/right` 是前后动作（顺序显式）；
- 模型输出：`has_boundary`(BCE) + `boundary`(121 类 CE，含 Null) + `left/right`(10 类 CE) + 可选 `window_soft`(soft CE/KL)；
- **不需要 120 帧输出**；`ds.targets()` 的逐帧展开只是可选工具，不是训练接口；
- 左右 CE 就是时序损失：分界前=左、后=右；不分帧时用 left 头当单动作；
- 边界用 CE，不做 0.1 s 锚框/偏移回归；0.1 s 只是标注步长。

![模型设计与损失](../../docs/images/模型设计_损失_20261116.png)

```python
ds.boundary(i)      # {'has','class','pos','left','right'}
ds.window_dist(i)   # 10 类窗口分布
ds.window_label(i)  # '走 | 跳'
```

## 索引 `windows_index.csv`

```
win_id, t_start_ms, t_end_ms, t_start, t_end,
video_name, video_start_ms, video_offset_ms,
row_start, row_end, n_rows, n_filled, n_missing, quality,
first_offset_ms, last_offset_ms,
static_label, dynamic_label, custom_label, note
```

- `row_start/row_end`：大表 0 基行号（闭区间），加载器据此取数；
- `video_offset_ms`：2 秒片在源视频里的起点；
- `first_offset_ms`：窗口内**第一个采样点**距 `t_start` 的毫秒数（相位/段首偏移诊断）；
- `last_offset_ms`：最后一个采样点距 `t_start` 的毫秒数；
- `n_rows`：窗口内真实采样点数（`<100` 的窗不会出现在表里）；
- `n_filled/n_missing`：按时间差诊断的槽位填充/缺失（`n_filled+n_missing = N×60`）；
- `static_label/dynamic_label/custom_label`：三层标签，空 = 未标；
- `note`：`overflow=`（超槽样本）、`overlap:`（重叠视频）。

同目录还有 `index_meta.json`（输入/参数/逐视频统计）、`report.md`、`by_video/*.csv`（索引视图）。

## 数据加载器（预留）

```python
import sys
sys.path.insert(0, "tools/滑窗标注")
from loader import WindowIndex
ds = WindowIndex("data/annot/20261105_103008/windows_index.csv",
                 "data/nov/01_pretrain_normal/20261105_103008.csv")
w = ds.window(0)                 # 行号区间 + 三层标签 + 元数据
t, x = ds.rows(0)                # 原始 t_ms[n] 与九轴[n,9]，不补槽
ds.set_layer(0, "dynamic", "走") # 层内替换，其他层保留
ds.summary()                     # 已标/未标/分层计数
```

**120 槽对齐、mask、归一化、batch、训练/验证划分都由模型侧实现**；本模块只保证按索引能从大表取到正确行并读写标签。

## 文件

| 文件 | 作用 |
|---|---|
| `config.py` | 路径、N/M、最小采样点、单层 9 动作、ffmpeg、推理环境探测 |
| `tableio.py` / `timelib.py` | 从 `标注工具` 复制的读表/时间工具 |
| `dataio.py` | 读九轴表 → `t_ms, x[n,9]`（排序、去重、哈希） |
| `video.py` | 扫视频文件夹、ffprobe、起点/偏移 |
| `grid.py` | 整秒网格、行区间、`<100` 剔除、缺失诊断、重叠去重 |
| `build_index.py` | CLI：建索引/报告/校验 |
| `slicer.py` | 2 秒小视频（ffmpeg，懒切） |
| `loader.py` | 预留数据加载接口（三层标签） |
| `main.py` | 五页签 GUI（`--smoke` 冒烟；`--tab N` 指定起始页，0–4） |
| `test_mode.py` | ① 页「连续切」内部模块：新表规范化 + 2 s 不重叠索引 + 全量无标签 txt + 隔离标记（无 CLI） |
| `batch_infer.py` | **④ 页批量推理后端**：一次加载模型跑完整个 txt 文件夹 → `<工程>/batch_infer/{predictions.csv,summary.json,predictions.json,progress.json}`（也可命令行单独跑） |
| `code/night_imu/downstream/deployed.py` | **部署包权重适配器**：发现 `dist/*/weights/registry.json` 的 5 个槽位、生成 ④ 页 entry，并提供 DL(`best.pt`) / ML(`random_forest.joblib`) 推理；顶层不 import torch，GUI 可安全加载 |
| `ui_theme.py` | 全局主题（配色/QSS/圆角卡片/架构与训练类型配色） |
| `timeline_bar.py` | 标注页时间轴（单游标分界/左右半区点击） |
| `soft_strip.py` | 分段软标签可视化条 |
| `soft_targets.py` | 窗口分布 / 分界目标 / 迁移 |
| `export_txt.py` | 每窗 txt：标注即写（无批量） |
| `video_player.py` | cv2 播放控件 |
| `slice_range.py` | 无 GUI 批量切片（CLI，按钮调用的底层） |
| `批量切片_gui.bat` | ②页按钮绑定的控制台入口（在上一级 `tools/` 下） |
| `selfcheck.py` | 无 GUI 自测（索引/窗口） |
| `tab_infer.py` | **④ 模型推理页**（单独/批量双模式；右侧上下分块：上=小视频+前后切窗+当前窗结果，下=全部结果表+概率分布） |
| `tab_history.py` | **⑤ 训练日志页**（历史 run 的 R²/F1 日志，三样式） |
| `selfcheck_pages.py` | ④⑤ 页离屏冒烟 + 三样式截图（`--shots <dir>`） |

## 实测（2026-11-16，11/05 + E: 15 段）

- 网格候选 5,840；有数据 2,257 窗；**剔除 <100 采样点 92 窗**；空窗 3,583 只计数；
- 最终 **2,165 窗**：ok 2,129 / pad 36；
- 逐视频 ok：0021 287、0022 108、0027 28、0028 60、0029 150、0005 76、0006 6、0007 522、0008 214、0032 124、0009 554；0023–0026 无数据；
- 全量 2 秒片：**2,165 片已切完（2026-11-16，38 分钟，1.00 s/片，失败 0，解码 cuvid）**；CPU 约 3 小时。

---

## ④ 模型推理页（2026-11-26 新增）

**选一个 `labels_txt/win_XXXXXX.txt` → 选一个已训练 checkpoint → 单窗推理 → 看预测与真值对照。**
**或切到「批量推理」→ 选一个全是 txt 的文件夹 → 用同一个 checkpoint 一次跑完全部窗 → 右侧上块逐窗看小视频、下块看全部结果与概率分布。**

左侧「标注 txt」卡片顶部有 `单独推理 / 批量推理（整个文件夹）` 单选；两种模式共用同一套模型 / 折 / 设备 / Python 选择。
模型下拉除了训练折，还包含 `dist/` 下导出的 **★ 部署权重 5 个槽位**（见下节）。

### 模型来源：部署包导出权重（2026-12-02 新增）

`dist/night_imu_pose_infer_20261130/weights/` 下的 5 个「最终交付」权重原先不会出现在 ④ 页，
因为 `registry.discover_models()` 只扫 `posttrain/runs` 与 `artifacts/downstream_runs`。
现由 `code/night_imu/downstream/deployed.py` 读该目录的 `registry.json` 补进下拉，**全程只读、不复制权重**：

| 槽位 | 类型 | 权重 | 类别 | 下拉显示 |
|---|---|---|---|---|
| `dl_4class` | DL | `best.pt` + `config.json` + `stats.json` | 4 类 `four_merge_walk_run` | `★ 部署权重 20261130 · dl_4class · TCN · 9ch · 四类` |
| `dl_5class` | DL | 同上 | 5 类 `five_merge_sit_stand` | 默认五项模型 |
| `dl_5class_r0` | DL | 同上 | 5 类 | 随机初始化 encoder 对照臂 |
| `ml_4class` | ML | `random_forest.joblib` + `prep.json` | 4 类 | `random_forest · 81 维特征` |
| `ml_5class` | ML | 同上 | 5 类 | `random_forest · 81 维特征` |

- 下拉第二级显示 `槽位 <key>（DL/ML · N 类 · fixed F1 · 测试窗数）`，指标取自各槽位 `manifest.json`；
- **DL** 走原有 torch 链（`build_downstream_model` + `best.pt` + 槽位 `stats.json`）；
  **ML** 走 `joblib` + 部署包自带的 `features_ml.py`（81 维统计+频谱特征）→ `predict_proba`，
  概率按 `clf.classes_` 映射回 `label_names` 顺序；ML 固定 CPU，选了 CUDA 会在警告里说明；
- 两条链都输出与单窗推理**完全相同**的 result JSON，因此真值对照（一致/不一致）、
  批量结果表、概率分布、小视频联动全部原样可用；
- 部署槽位不参与 `fold_video_status` 的留出折判定（无 `video_split`），不下发「未记录视频划分」警告；
- 实测与部署包官方 `cli_predict.py` **逐值一致**（`dl_5class` / `ml_5class` 概率差异 < 0.0005，
  仅来自三位小数四舍五入）。

> 兼容提示：部署版 `config.json` 的目录名是槽位名（`dl_5class`）而不是 `baseline6`，
> 所以 `describe_checkpoint()` 会先识别 `registry.json` 再走适配器，**不会**误用「目录名即 mode」的推断。

### 数据来源：只用 txt 行号，不读任何 npy

1. 解析 txt：`win_id / video_name / row_start / row_end / t_start / n_rows / mode / whole/left/right / has_label ...`；
2. 找原表：同工程 `index_meta.json` 的 `data.path`（11/05 → `data/nov/03_annotate_20261105/20261105_103008.csv`；
   11/21 → `data/nov/04_annotate_20261121/20261121_095543.csv`）；找不到则弹「改选原始 CSV…」（可覆盖）；
3. `read_session` 读原表（`t_ms + 6 轴`，排序去重）→ `to_physical`；
4. **行号切片** `[row_start, row_end]`（0 基闭区间）→ 按「首点进槽 0、`round(Δt/16.667ms)` 递推」重建 120×6（缺失槽 NaN）；
5. 页面显示校验结果：`row_end-row_start+1 == n_rows`、有效槽 == n_rows、首点相对 `t_start` 偏移；
6. 9 通道（v6）或 10 通道（v4/v5 历史，含 valid）装配 → 用模型自己的 `stats.json` 归一化 → 前向。

> 因此**任何新标注的 txt 都能推理**（不需要先跑 `downstream build` 生成 npy）；
> 也不依赖 `posttrain/data/frozen*/downstream/windows.npy` 或 `artifacts/corpus_*`。

### 推理环境（重要）

本 GUI 进程（anaconda base）**不能 import torch**，推理由 **DL2027 子进程**执行：

- 自动顺序：环境变量 `NIGHT_IMU_PY` → `_settings.json:infer_python` → 已知 DL2027 路径
  `python` → 当前解释器；
- ④页「检测」按钮会子进程跑 `import torch` 并显示 torch/CUDA 版本；
- 设备默认 CPU（单窗足够快，约 1–8 s，含 torch 加载）；可切 CUDA；
- 一次只跑一个推理，运行中按钮禁用；**单窗超时 120 s、批量超时 3600 s** 自动终止；
- 批量模式由 GUI 起 DL2027 子进程跑 `batch_infer.py`，每 400 ms 轮询 `progress.json` 显示
  「已推理 N / 总数 · ETA」，完成判定以子进程退出为准（进度文件只用于显示）。

### 页面行为

- **实验 / 折** 两级下拉：训练实验来自 `posttrain/runs/<run>/<variant>`（TCN / TCN+TF / 其他架构自动出现），
  另有 `★ 部署权重 …` 5 个槽位（DL/ML，见上节）；折来自该实验的 `fold`；默认自动选「**该 txt 视频是 test 的折**」，并给状态徽章：
  `留出折·可信`（绿）/ `参与训练·乐观`（橙）/ `域外·未见过`（灰）；
- 结果区显示：预测标签 + 置信度、top-k 概率条、真值对照（whole 或 split 左右）、
  窗口校验（行区间/n_rows/有效槽/首点偏移）、模型信息（arch/in_ch/label_set/该折 fixed F1/support/best epoch）、
  警告（跨天域外、旧 10 通道口径、无真值等）、「复制结果 JSON」。

### 批量推理（2026-12-02 新增）

**输入**：任意一个含 `win_*.txt` 的文件夹（一般是 `<工程>/labels_txt/`）；
**模型**：用 ④ 页当前「实验 / 折」下拉选定的 checkpoint（不另选）；
**输出**：`<工程>/batch_infer/`（不写回 txt、不碰原始 CSV/MP4）。

工程目录推断：文件夹名为 `labels_txt` → 取其父目录；否则取文件夹本身。
原表优先 `<工程>/index_meta.json:data.path`，也可由 ④ 页「改选原始 CSV…」覆盖。

右侧改为 **QSplitter 上下两块**：

| 块 | 内容 |
|---|---|
| **上块** | `VideoPlayer` 小视频（`<工程>/video/win_%06d.mp4`，按 `win_id` 对应）+ `◀ 上一窗 / 播放·暂停 / 下一窗 ▶` + 当前窗的预测 / 置信度 / 真值一致·不一致 / top-k 概率条 / 窗口与模型信息（复用单窗结果卡片） |
| **下块** | 汇总条（成功/失败、均置信、设备、有标签一致率、耗时）+ **全局类别概率分布**（预测占比 / 平均概率，每类一条进度条）+ **全部窗结果表**（win / 视频 / 时间 / 预测 / 置信度 / 真值 / 对错） |

- 表格点任一行 → 上块跳到该窗并加载对应小视频；前后切窗同样联动表格高亮；
- 小视频找不到时显示占位文字（不报错、不中断推理）；
- 真值来自 txt 的 `whole / left / right`（经 `map_labels()` 映射到模型 `label_set`）：
  有标签 → 表格「一致 / 不一致」绿红 + 上块「真值：…　一致/不一致」；无标签 → `—` / 「真值：无」；
- 单窗模式下「上一窗 / 下一窗」会懒扫描当前 txt 所在目录，同样可前后翻窗（不自动重新推理）。

`predictions.json` 每行含 `probs`（全类概率）、`gt`、`hit`、`has_label`，GUI 直接读它渲染；
`predictions.csv` / `summary.json` 供外部分析；`progress.json` 只用于进度显示。

### 命令行等价用法

```bat
cd code
python -m night_imu.downstream infer ^
  --run-config ..\posttrain\runs\cv_five_v6\baseline_five_v6\0007\baseline6\config.json ^
  --txt ..\data\annot\20261105_103008\labels_txt\win_000732.txt ^
  --device cpu --out %TEMP%\infer.json
```

输出 JSON：`ok / run / txt / window(含 checks) / prediction(probs,topk) / warnings / env`。

批量推理等价命令（④ 页的「开始批量推理」就是这样拼的；`--project` / `--out-csv` /
`--out-json` 作为兼容旧调用保留，主口径是 `--txt-dir` + `--out-dir`）：

```bat
python tools\滑窗标注\batch_infer.py ^
  --txt-dir "data\annot\20261201_test\labels_txt" ^
  --run-config "<④ 页当前选中 checkpoint 的 config.json>" ^
  --checkpoint "<对应的 best.pt>" ^
  --device cuda ^
  --out-dir "data\annot\20261201_test\batch_infer" ^
  --progress "data\annot\20261201_test\batch_infer\progress.json"
```

`--checkpoint` 可省略（后端按 `config.json` 自动定位）；`--data-csv` 可覆盖 `index_meta.json` 的原表；
`--limit N` 用于小批量调试。

## ⑤ 训练日志页（2026-11-26 新增）

只读扫描并归一化历史训练产物，纵向条形展示，供快速对比：

- **数据源**：`artifacts/pretrain/<run>/`（预训练 R²/MSE）、`posttrain/runs/<run>/<variant>/cv_summary.json`
  与逐折 `best.pt/fold.json`（下游 F1）、`posttrain/runs/<run>/<mode>/test.json`（早期单跑）、
  `artifacts/downstream_runs/`（旧产物）、`artifacts/ml/<run>/metrics.json`（传统机器学习，未来约定）；
- **归一化规则**：`fixed = test.macro_f1_fixed`，旧产物缺失时用各折 `per_class_f1` 均值重算；
  0005 这类 `support=0` 的空折**从均值/加权/计数中剔除**并在明细注明（v6/combined 的存档均值因此与原始
  `cv_summary.json` 略有差异）；`present-only` 含空折 `-1.0` 时只显示"原始值仅供参考"；
- **训练类型**：仅预训练 / 预训练→下游微调 / 冻结 encoder 微调 / 从零下游（scratch）/ 机器学习；
- **三种样式**（下拉切换，记住选择）：A 卡片条（默认）/ B 时间轴 / C 紧凑表格条；
- 筛选：训练类型、架构、搜索、是否包含冒烟 run；点「展开」看逐折明细、metric_notes、warnings、产物路径。

## 连续切测试工程（2026-12-02，2 s 不重叠 / 可标注可不标注）

给 `new/` 里的**新九轴数据**做演示：按时间轴**顺着 2 s 连续切**（`window=2, stride=2`，
**不做 1 s 滑动重叠**），生成**默认无标签**的 txt。**没有第 ⑥ 页**，仍在原来 5 页里操作。

### 与常规标注工程的区别

| 项 | 常规工程 | 连续切测试工程 |
|---|---|---|
| 步长 | 1 s（重叠） | **2 s（不重叠，`overlap=0`）** |
| txt 标签 | 只保留标注过的窗 | **全量 1159 个，默认 `mode=none / has_label=0`** |
| ③ 标注页 | 可写标签 | **同样可写，标签区不置灰**（可不标注，也可随时标注） |
| ④ 推理 | 有真值 → 一致/不一致 | **批量模式**：无标签 → 「真值：无」/ 表格 `—`；标注后 → **一致/不一致（绿/红）** + 全量结果表与概率分布 |
| 用途 | 训练 / 评估 | 仅演示推理，不进训练、frozen、npy、PPT 数据源 |

### 隔离与数据兼容

- 工程目录 `data/annot/20261201_test/` 下写 `TEST_MODE.json` 作为隔离标记；
  **它只作标记，不禁用任何 UI**；原始 `new/` 下 CSV/MP4 全程只读，不写回、不改名；
- 新表时间列是 `sample_time`（无 `t_ms`），而旧 `read_session()` 固定 `usecols=["t_ms", ...]`；
  工程内派生 `session_norm.csv`（`t_ms, ax..mz`），`index_meta.json:data.path` 指向它，
  **不改全局加载器**、不污染其它工程；
- `has_label=0` 的 txt 可被 `downstream/infer.py` 正常接受（只加一条 warning，不阻断）；
- **可标注可不标注**：③ 页打标后 `export_txt.write_one()` 覆盖该窗 txt 为带标签版本，
  ④ 页 `_render_gt_compare()` 用 `pred_label in gt_whole` 给出「一致 / 不一致」（`OK/BAD` 绿红）；
  清除标签时**不删文件**，而是重写回无标签 txt，保证该窗仍能直接推理。

### 操作流程（原 5 页内）

1. **① 数据/视频**：勾选「连续切（步长=窗口，不重叠）」→ 步长自动锁成 2 s，
   点「生成切分报告」走 `test_mode.build_test_project()`：规范化表 + 连续切索引 +
   全量无标签 txt + 隔离标记（`test_mode.py` 无 CLI，是 ① 页内部调用模块）；
2. **② 切分报告**：CUDA/NVENC 批量切片（`slice_range.py`，`h264_nvenc + cuda`，锁 P0）；
3. **③ 标注**：**标签区正常可用**。不标注就直接下一步；标注则写出带标签 txt；
4. **④ 模型推理**：勾「批量推理（整个文件夹）」→ 选 `20261201_test/labels_txt` →
   选 checkpoint → 点「开始批量推理」。右侧上块逐窗看小视频与预测，下块看全部结果表与
   概率分布；无标签窗显示「真值：无」，已标注窗显示「真值：…　一致 / 不一致」。
   也可切回「单独推理」逐窗跑。

相关命令行等价（批量推理现在**就在 ④ 页内**，命令行只是备用）：

```bat
:: 全量切片
python tools\滑窗标注\slice_range.py --out "data\annot\20261201_test" --start 0 --count 1159 --no-monitor --log "data\annot\20261201_test\slice_last.log"
:: 批量推理（必须 DL2027 环境，base 不能 import torch）
python tools\滑窗标注\batch_infer.py --txt-dir "data\annot\20261201_test\labels_txt" --run-config "<run 的 config.json>" --device cuda --out-dir "data\annot\20261201_test\batch_infer"
```

### 本次实测（2026-12-02）

- 17 个 MP4 / 263,398 行 → **1,159 个连续窗**（`overlap=0`），1,159 个无标签 txt；
- CUDA 全量切片：**1159/1159，失败 0，平均 1.249 s/片，总 1542.8 s**，`h264_nvenc + cuda`，`video/*.mp4` 1159 个（6.5 GB）；
- 批量推理（早期命令行版）：**1,159 成功 / 0 失败，CUDA 约 5.7 s**；类别分布
  站/坐 681、跳 176、侧躺 171、走 130、跑 1；平均置信度 0.4114、低置信窗 953
  （域外数据，置信度偏低属预期，不能当泛化指标）；
- **④ 页批量推理链路实测（2026-12-02 下午）**：GUI 自动选中的
  `cv_five_v5 / 0005 / tcn` checkpoint 跑全量 → **1,159 成功 / 0 失败，CUDA 5.93 s**；
  类别分布 站/坐 424、走 332、跳 264、侧躺 102、跑 37，均置信 0.6943
  （换 checkpoint 后数值与上面不同，属正常；域外数据仍不能当泛化指标）；
  离屏验证：5 页构造、mode 切换（`开始推理` ↔ `开始批量推理`）、1159 行结果表、5 条概率分布、
  表格点击跳窗、前后切窗，`win_000000 / 000001 / 000500 / 001158.mp4` 一一对应且 `cap=True`；
  带标签小批量（2 标 1 未标）→ 表格「一致 / 不一致 / —」、上块
  「真值：站/坐　一致」「真值：侧躺　不一致」「真值：无」、一致率 50%；
- 离屏冒烟：5 页构造通过、扫描到 317 个 checkpoint、③ 页标签区 `isEnabled()=True`、
  `config.list_annot_projects()` 能发现 `20261201_test`。

## 模型 / 产物存放约定（只读发现，不复制权重）

| 产物 | 位置 | 被谁发现 |
|---|---|---|
| 预训练 encoder/MAE | `artifacts/pretrain/<run>/{config.json,best.json,encoder.pt,model.pt}` | ⑤ |
| 下游折 checkpoint | `posttrain/runs/<run>/<variant>/<fold>/<mode>/{config.json,best.pt,best.json,test.json}` + 父级 `fold.json` | ④⑤ |
| 下游单跑 | `posttrain/runs/<run>/<variant>/<mode>/{config.json,best.pt,test.json}`（无 fold 目录） | ④⑤ |
| CV 汇总/报告 | `posttrain/runs/<run>/<variant>/{cv_summary.json,report.html}` | ⑤ |
| 旧下游产物 | `artifacts/downstream_runs/<mode>/{config.json,best.pt,test.json}` | ④（标 legacy）⑤ |
| 部署包导出权重 | `dist/<pkg>/weights/{registry.json, <slot>/{best.pt,config.json,stats.json} 或 {random_forest.joblib,prep.json,manifest.json}}` | ④（★ 部署权重） |
| 传统机器学习（未来） | `artifacts/ml/<run>/metrics.json`（`{model_type:"ml", model, trained_at, task, data, metrics:{accuracy,f1,r2,...}, notes}`） | ⑤（当前空状态） |

**新增一次训练后不需要改代码**：④ 页刷新即出现新架构/新折（模型架构来自 `config.json.mode_cfg.encoder`；
不在内置已知列表的架构只给提示、不隐藏；是否真正支持由 DL2027 侧当前推理代码判定）；⑤ 页刷新即出现新日志。页面不写任何产物。

## ④⑤ 自测

```bat
set QT_QPA_PLATFORM=offscreen
python tools\滑窗标注\selfcheck_pages.py --shots %TEMP%\night_imu_preview
```

离屏构造 5 页窗口、切到 ④⑤、扫描模型/日志、循环三种日志样式，可选输出截图（仅写 `%TEMP%`）。

## 常见问题（④ 页）

| 现象 | 处理 |
|---|---|
| 「找不到该 txt 对应的原始会话表」 | 同工程缺 `index_meta.json` 或原表被移走 → 点「改选原始 CSV…」手动指定 |
| 「行号越界」 | txt 与所选原表不是同一次标注 → 改选正确原表；不要用别的会话 CSV 硬跑 |
| 「推理环境不可用 / import torch 失败」 | 在④页把解释器改成 DL2027 的 python，或设置环境变量 `NIGHT_IMU_PY` |
| 结果与 txt 真值不一致 | 看状态徽章：`参与训练`/`域外` 时不能当泛化指标；`留出折·可信` 才是该折的独立评估 |
| 旧 v4/v5 checkpoint | 10 通道历史口径，结果与 v6 9 通道不可直接比较（页面会提示） |
| `dist/.../weights/` 的权重找不到 | 已接入 ④ 页：下拉找 `★ 部署权重 20261130 · <槽位名>`；ML 槽位固定 CPU 且忽略 CUDA 设置（警告里会说明） |
| 部署权重推理报「加载部署权重失败」 | 缺 `dl_*/{best.pt,config.json,stats.json}` 或 `ml_*/{random_forest.joblib,prep.json,manifest.json}` 之一，或 DL2027 环境缺 `joblib/sklearn` |
