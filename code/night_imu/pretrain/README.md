# pretrain

预训练入口与产物都收敛在这里；共享的数据/模型/评估模块仍在 `night_imu/{data,models,preprocess,eval}`，
避免下游重复实现。

## 入口

```bat
python -m night_imu.pretrain --config configs/pretrain_mae_v4.json
python -m night_imu.pretrain --config configs/pretrain_mae_v4.json --smoke --cpu
```

兼容旧入口：

```bat
python -m night_imu.cli train-mae --config configs/pretrain_mae_v4.json
```

## 结构

- `train.py`：MAE 训练循环、验证、best 保存；
- `__main__.py`：本包独立 CLI；
- 预训练配置：`code/configs/pretrain_*.json`；
- 预训练产物：`artifacts/pretrain/*_v4/{encoder.pt,model.pt,best.json,...}`。

下游代码在 `night_imu/downstream`，只加载 `encoder.pt`，不 import 预训练训练循环。
