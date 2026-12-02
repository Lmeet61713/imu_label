# code —— 犬类九轴 IMU：预训练 + 下游

- **预训练**：`night_imu.pretrain` / `night_imu.cli train-mae`，数据 → MAE → `encoder.pt`；
- **下游**：`night_imu.downstream`，独立 CLI，两种 mode：`baseline6`（工业六轴基线）、`split_lr`（左右分段 + boundary）；
- 共享数据/模型/评估在 `night_imu/{data,models,preprocess,eval}`，避免预训练/下游重复实现。

## 环境

- 必须用 **DL2027**（GPU）：`python`
- 关键版本：Python 3.12.14、torch 2.11.0+cu128、CUDA 12.8、RTX 3070 Ti 8 GB。
- 复杂训练一律 CUDA；只有 `--smoke`/单测允许 CPU。

## 快速开始

```bat
cd code

:: 环境自检
python -m night_imu.cli doctor --config configs/pretrain_mae_v4.json

:: 构建 v4 语料（37,927 个 2 s 窗；train 32,963 / val 4,964；8 会话，含 11/19）
python -m night_imu.cli build-corpus --config configs/pretrain_mae_v4.json

:: 默认 TCN
python -m night_imu.cli train-mae --config configs/pretrain_mae_v4.json

:: 消融：1DCNN / CNN+TF / TCN+TF / TCN+CBAM
python -m night_imu.cli train-mae --config configs/pretrain_cnn_v4.json
python -m night_imu.cli train-mae --config configs/pretrain_cnn_tf_v4.json
python -m night_imu.cli train-mae --config configs/pretrain_tcn_tf_v4.json
python -m night_imu.cli train-mae --config configs/pretrain_tcn_cbam_v4.json

:: 单测（CPU 可跑）
python -m unittest discover -s tests -v

:: 下游：审计标注 → 构建 → 训练（mode 由命令选择）
python -m night_imu.downstream audit-annotations --config configs/downstream_v1.json
python -m night_imu.downstream build --config configs/downstream_v1.json
python -m night_imu.downstream train --config configs/downstream_v1.json --mode baseline6
python -m night_imu.downstream train --config configs/downstream_v1.json --mode split_lr
python -m night_imu.downstream compare --config configs/downstream_v1.json

:: 单窗推理：txt 行号 → 原表区间 → checkpoint（不依赖 npy；GUI ④页同一后端）
python -m night_imu.downstream infer ^
  --run-config ..\posttrain\runs\cv_five_v6\baseline_five_v6\0007\baseline6\config.json ^
  --txt ..\data\annot\20261105_103008\labels_txt\win_000732.txt --device cpu --out %TEMP%\infer.json
```

预训练独立入口：`python -m night_imu.pretrain --config configs/pretrain_mae_v4.json`。
下游独立入口：`python -m night_imu.downstream ...`；预训练/下游包互不 import 训练循环。

旧 `configs/*_v3.json`、`*_v2`（无后缀）分别对应 `corpus_v3`、`corpus_v2`，用于复现旧结果。

## 数据层

`artifacts/corpus_v4/`（8 会话，含 11/19）：

| 文件 | 形状 | 说明 |
|---|---|---|
| `windows.npy` | `[37927,120,6] float32` | acc(g) + gyro(dps) 物理单位 |
| `masks.npy` | `[37927,120] uint8` | 1=有效槽 |
| `meta.csv` | — | session/seg/t0/行号/split |
| `stats.json` | `[10]` | 9 通道 mean/std（3,817,590 个有效值） |
| `audit.json` | — | 8 会话/无 11/05/mask 和 |

重力 3 通道不在 npy 里，训练时由 acc 现算，避免 mask 泄漏。

## 下游（2026-11-20）

- 标签 schema：`night_imu/labels.py` v2，10 类；定制层用「趴着」替换旧「转圈圈」；
- 清洗/构建：`night_imu/data/downstream.py`；
- Dataset/loader：`night_imu/downstream/dataset.py`；
- 模型：`night_imu/downstream/model.py`；
- 训练：`night_imu/downstream/train.py`；
- 详细说明：`night_imu/downstream/README.md`。

当前真实数据（2026-11-20 11:32 后）：

- 1556 个 labels_txt；清洗后 1518 窗（1237 whole + 281 boundary），38 partial 隔离；2 个 split 优先级覆盖；
- `artifacts/downstream_v1/` 已生成，`audit` 通过；
- split `code/configs/downstream_split_v1.json` 为 8/1/2 视频级（11 个视频全部进入；val 只有 3 类，正式实验需 group CV）；
- 两种 mode 默认共用 `tcn_v4` encoder，只改下游头/标签，便于公平比较。
- 下游 smoke/全量结果在 `artifacts/downstream_runs/{baseline6,split_lr}/`；
- 后训练实验区：`posttrain/`（frozen 只读快照、six/five 配置、runs、viz 分开）。

## 预训练结果（v4，80 epoch，seed=42）

跨语料比较用**物理单位**：各 run 的 stats 不同，归一化 MSE / pooled R² 不可直接横比。
下表把预测反归一化回 g/dps，在同一个 val（11/15）上重算。

| encoder | 参数 | s/epoch | v3 物理 pooled | v4 物理 pooled | Δ | v3 macro | v4 macro | Δmacro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cnn` | 141,194 | 4.3 | 0.3450 | 0.3500 | +0.0049 | 0.4525 | 0.4579 | +0.0054 |
| `cnn_tf` | 248,970 | 6.3 | 0.3675 | 0.3857 | **+0.0182** | 0.4723 | 0.4872 | **+0.0150** |
| `tcn` | 141,194 | 4.5 | 0.3923 | 0.4049 | +0.0126 | 0.4907 | 0.5028 | +0.0121 |
| `tcn_cbam` | 142,232 | 5.8 | 0.3947 | 0.4038 | +0.0091 | 0.4922 | 0.5012 | +0.0090 |
| `tcn_tf` | 248,970 | 6.4 | 0.3979 | **0.4106** | +0.0127 | 0.4976 | **0.5078** | +0.0102 |

> **口径提醒**：旧的 **0.6903** 是“归一化 pooled R²”；上表的 **0.4049** 是
> “物理单位 pooled R²”。两者不能直接比。同口径：归一化 pooled 0.6904→0.6806，
> 物理 pooled 0.3923→0.4049，macro 0.4907→0.5028。物理 pooled 低是因为分母用了
> 跨通道全局均值（acc≈1 g，gyro≈0），跨通道均值差放大了 SST。

- 11/19 加入后，**所有模型每通道都升**；gyro_x/gyro_y 提升最明显。
- 归一化 pooled R² 反而降（TCN 0.6904→0.6806），是 stats 变化 + 跨通道全局中心化造成的口径问题；
  物理单位 pooled 0.3923→0.4049，说明表示本身更好。**不要用归一化 MSE 做跨语料结论。**
- v4 单 seed 名义排名：TCN+TF 0.4106 / macro 0.5078 > TCN 0.4049 / 0.5028 >
  TCN+CBAM 0.4038 / 0.5012 > CNN+TF 0.3857 / 0.4872 > CNN 0.3500 / 0.4579。
- TCN+TF 只比 TCN 高 0.005，仍是单 seed；**默认保持 TCN**，换模型需 3 seed + LOO。

对比图：`artifacts/pretrain/metrics_dashboard_v4.png`（主指标）、
`artifacts/pretrain/macro_trend_v2_v3_v4.png`（跨版本趋势）、
`artifacts/pretrain/encoder_dashboard_v4.png`（四联图）；
口径说明：`docs/指标说明_20261119.html`；明细：`artifacts/pretrain/v3_v4_physical_metrics.json`。

## encoder 与 decoder

- `encoder.pt`：只含 encoder（TCN 或 TCN+TF/CNN+TF 的整个编码器），**下游只加载这个**；
- `model.pt`：含 `encoder.*` + `decoder.*` + `gravity_head.*` + `hf_head.*`；
- TCN+TF/CNN+TF 的 Transformer 在 `encoder.tf` 里，属于 **encoder**，不是 decoder；
- MAE 的 decoder 是 `MAEDecoder`（`Conv1d(64→64)→GELU→Conv1d(64→6)`），
  只用于重建，训练完丢弃。要单独取：

```python
m = MAE(encoder=build_encoder("tcn_tf", in_ch=10, width=64, blocks=5))
m.load_state_dict(torch.load("artifacts/pretrain/tcn_tf_v4/model.pt", weights_only=True))
dec = m.decoder
```

## 独立复现

`scripts/repro_tcn_tf.py`：**只依赖 torch + numpy，不 import night_imu**，把数据读取、
重力/mask/归一化、TCN、Transformer、MAE decoder、辅助头、loss、训练/验证全部写在一个文件里。
它当前从 `corpus_v3` 开始，参考结果 val MSE **0.26076**、R² **0.69566**（与 `tcn_tf_v3` 基本逐位一致）。

## 不做

- 下游 boundary 的独立 npy/多任务大模型（当前 boundary 只做索引 + split_lr 头）；
- AR 对照、SupCon（Transformer/CBAM 只做消融，单 seed +0.005，未采用）；
- 公开语料、磁力计。
