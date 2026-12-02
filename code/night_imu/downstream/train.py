# -*- coding: utf-8 -*-
"""下游训练：baseline6 / split_lr 两种 mode（v6：9 通道，无 valid）。

缺失槽已在 Dataset 里线性填好；早停监控 val loss，best 按 fixed macro-F1 选，
test 使用 best checkpoint。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset, WeightedRandomSampler

from ..config import ensure_dir, project_path, resolve_device, save_json, set_seed
from ..early import EarlyStopper
from .dataset import DownstreamDataset, make_loader
from .metrics import (
    boundary_accuracy,
    boundary_mae,
    confusion_matrix,
    exact_match,
    macro_f1,
    macro_f1_fixed,
    micro_f1,
    per_class_f1,
    per_class_support,
    precision_recall_f1,
)
from .model import build_downstream_model


def _mode_cfg(cfg: dict, mode: str) -> dict:
    modes = cfg.get("modes") or {}
    if mode not in modes:
        raise ValueError("config.modes 缺少 mode=%s" % mode)
    m = dict(modes[mode])
    ckpt = m.get("encoder_ckpt")
    if ckpt:
        m["encoder_ckpt"] = str(project_path(ckpt))
    return m


def _to_device(batch: dict, device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _masked_bce(logits, target, mask):
    m = mask.bool()
    if not m.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[m], target[m])


def center_loss(z, y, centers, momentum: float = 0.9):
    """类内紧凑损失：样本到自身类中心的均方距离（除以特征维度）。

    centers: [C, D] 普通 tensor（跨 epoch 保留），本函数按 batch 滑动更新且 detach。
    """
    z = z.float()
    if z.dim() != 2:
        z = z.reshape(z.shape[0], -1)
    dim = int(z.shape[1])
    with torch.no_grad():
        for c in torch.unique(y):
            idx = int(c)
            if idx < 0 or idx >= centers.shape[0]:
                continue
            sel = y == c
            if not bool(sel.any()):
                continue
            centers[idx].mul_(momentum).add_(z[sel].mean(0), alpha=1.0 - momentum)
    dist = ((z - centers[y]) ** 2).sum(1) / float(dim)
    return dist.mean()


def supcon_loss(z, y, temperature: float = 0.1):
    """监督对比损失（NT-Xent）：同 batch 同类为正、异类为负，L2 归一化。"""
    z = F.normalize(z.float(), dim=1)
    b = int(z.shape[0])
    if b < 2:
        return z.sum() * 0.0
    logits = torch.matmul(z, z.t()) / float(temperature)
    eye = torch.eye(b, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, -1e9)  # 有限负值，避免 0 * -inf = NaN
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & (~eye)
    pos_count = pos.sum(1)
    valid = pos_count > 0
    if not bool(valid.any()):
        return z.sum() * 0.0
    loss = -(log_prob * pos.float()).sum(1) / pos_count.clamp(min=1).float()
    return loss[valid].mean()


def _batch_loss(model, mode, batch, loss_type="bce", class_weights=None,
                inter_cfg=None, centers=None):
    out = model(batch["x9"])
    if mode == "baseline6":
        if loss_type == "ce":
            target = batch["y_whole"].argmax(1)
            base = F.cross_entropy(out["logits"], target, weight=class_weights)
        else:
            target = None
            base = F.binary_cross_entropy_with_logits(out["logits"], batch["y_whole"])
        if not bool((inter_cfg or {}).get("enable", False)):
            return base, out
        feat_key = str(inter_cfg.get("feat", "z"))
        feat = out[feat_key]
        if target is None:
            target = batch["y_whole"].argmax(1)
        kind = str(inter_cfg.get("type", "center"))
        if kind == "center":
            if centers is None:
                raise ValueError("inter_loss.type=center 需要传入 centers")
            inter = center_loss(feat, target, centers,
                                momentum=float(inter_cfg.get("momentum", 0.9)))
        elif kind in ("supcon", "contrastive", "nt_xent"):
            inter = supcon_loss(feat, target,
                                temperature=float(inter_cfg.get("temperature", 0.1)))
        else:
            raise ValueError("未知 inter_loss.type：%s" % kind)
        out["ce_loss"] = base.detach()
        out["inter_loss"] = inter.detach()
        return base + float(inter_cfg.get("weight", 0.05)) * inter, out
    if mode == "split_lr":
        b = F.cross_entropy(out["boundary"], batch["boundary"])
        l = _masked_bce(out["left"], batch["y_left"], batch["side_mask"][:, 0])
        r = _masked_bce(out["right"], batch["y_right"], batch["side_mask"][:, 1])
        return b + l + 0.5 * r, out
    raise ValueError(mode)


def _class_weights(ds, device):
    ys = []
    is_subset = hasattr(ds, "dataset")
    base = ds.dataset if is_subset else ds
    ids = ds.indices if is_subset else range(len(base))
    for i in ids:
        s = base.samples[int(i)]
        ys.append(int(np.argmax(s["y_whole"])))
    counts = np.bincount(np.asarray(ys, np.int64), minlength=base.num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (len(counts) * counts)
    return torch.tensor(w, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate(model, loader, mode, device, max_batches=32, loss_type="bce"):
    model.eval()
    ys, ps, bts, bps, lms, rms, split_flags = [], [], [], [], [], [], []
    yls, yrs, pls, prs = [], [], [], []
    loss_sum = 0.0
    n_loss = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = _to_device(batch, device)
        out = model(batch["x9"])
        if mode == "baseline6":
            ys.append(batch["y_whole"].cpu())
            if loss_type == "ce":
                l = F.cross_entropy(out["logits"], batch["y_whole"].argmax(1),
                                    reduction="sum")
                pred = torch.zeros_like(out["logits"]).scatter_(
                    1, out["logits"].argmax(1, keepdim=True), 1.0)
                ps.append(pred.cpu().bool())
            else:
                l = F.binary_cross_entropy_with_logits(
                    out["logits"], batch["y_whole"], reduction="sum")
                ps.append((out["logits"].sigmoid() >= 0.5).cpu())
            loss_sum += float(l)
            n_loss += int(batch["y_whole"].shape[0])
        else:
            bts.append(batch["boundary"].cpu()); bps.append(out["boundary"].argmax(1).cpu())
            lms.append(batch["side_mask"][:, 0].cpu())
            rms.append(batch["side_mask"][:, 1].cpu())
            yls.append(batch["y_left"].cpu()); yrs.append(batch["y_right"].cpu())
            pls.append((out["left"].sigmoid() >= 0.5).cpu())
            prs.append((out["right"].sigmoid() >= 0.5).cpu())
            split_flags.append(batch["is_split"].cpu())
    if mode == "baseline6":
        if not ys:
            return {"score": -1.0}
        y = torch.cat(ys).numpy(); p = torch.cat(ps).numpy()
        return {
            "score": macro_f1(y, p),
            "macro_f1": macro_f1(y, p),
            "macro_f1_fixed": macro_f1_fixed(y, p),
            "micro_f1": micro_f1(y, p),
            "exact_match": exact_match(y, p),
            "per_class_f1": per_class_f1(y, p),
            "support": per_class_support(y),
            "confusion": confusion_matrix(y, p, y.shape[1]),
            "prf": precision_recall_f1(y, p),
            "loss": float(loss_sum / max(1, n_loss)),
            "n_samples": int(len(y)),
        }
    if not bts:
        return {"score": -1.0}
    yl = torch.cat(yls).numpy(); yr = torch.cat(yrs).numpy()
    pl = torch.cat(pls).numpy(); pr = torch.cat(prs).numpy()
    lm = torch.cat(lms).numpy().astype(bool)
    rm = torch.cat(rms).numpy().astype(bool)
    lf = macro_f1(yl[lm], pl[lm]) if lm.any() else 0.0
    rf = macro_f1(yr[rm], pr[rm]) if rm.any() else 0.0
    bt = torch.cat(bts).numpy(); bp = torch.cat(bps).numpy()
    bacc = boundary_accuracy(bt, bp)
    score = 0.4 * bacc + 0.3 * lf + 0.3 * rf
    return {"score": float(score), "boundary_acc": bacc,
            "boundary_mae": boundary_mae(bt, bp, torch.cat(split_flags).numpy()),
            "left_macro_f1": lf, "right_macro_f1": rf,
            "loss": float("nan"), "n_samples": int(len(bt))}


def train_downstream(cfg: dict, mode: str | None = None, smoke: bool = False,
                     video_split: dict[str, str] | None = None,
                     synth_bank=None) -> dict:
    mode = mode or str((cfg.get("downstream") or {}).get("mode", "baseline6"))
    mode_cfg = _mode_cfg(cfg, mode)
    data_dir = project_path(cfg["data_dir"])
    out_base = project_path(cfg.get("train_dir") or "artifacts/downstream_runs")
    out_dir = ensure_dir(out_base / mode)
    dcfg = cfg.get("downstream") or {}
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg.get("device", "cuda"),
                            require_cuda=bool(cfg.get("require_cuda", True)) and not smoke)
    if smoke and device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    aug_cfg = dcfg.get("augment") if isinstance(dcfg.get("augment"), dict) else None
    train_ds = DownstreamDataset(data_dir, "train", mode,
                                 label_set=str(dcfg.get("label_set", "all10")),
                                 dominance=float(dcfg.get("dominance", 0.7)),
                                 video_split=video_split,
                                 augment=aug_cfg,
                                 synth_bank=synth_bank,
                                 domain_balance=dcfg.get("domain_balance"),
                                 border_filter=dcfg.get("border_filter"))
    _border = getattr(train_ds, "border_summary", None)
    if _border:
        print("border_filter: 过滤前 %s -> 过滤后 %s"
              % (_border["before"], _border["after"]))
    val_ds = DownstreamDataset(data_dir, "val", mode,
                               label_set=str(dcfg.get("label_set", "all10")),
                               dominance=float(dcfg.get("dominance", 0.7)),
                               video_split=video_split)
    num_classes = train_ds.num_classes
    sampler = None
    if (not smoke and getattr(train_ds, "sample_weights", None) is not None
            and bool((dcfg.get("domain_balance") or {}).get("enable", False))):
        weights = torch.as_tensor(train_ds.sample_weights, dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights),
                                        replacement=True)
        print("domain_balance:", getattr(train_ds, "domain_summary", {}))
    loss_type = str(dcfg.get("loss", "bce"))
    class_weights = None
    if mode == "baseline6" and loss_type == "ce" and bool(dcfg.get("class_weight", False)):
        class_weights = _class_weights(train_ds, device)
        _cap = dcfg.get("class_weight_cap")
        if _cap is not None:
            class_weights = class_weights.clamp(max=float(_cap))
        print("class_weights", [round(float(x), 3) for x in class_weights.tolist()])
    if smoke:
        train_ds = Subset(train_ds, list(range(min(32, len(train_ds)))))
        val_ds = Subset(val_ds, list(range(min(16, len(val_ds)))))
    bs = int(dcfg.get("batch_size", 32))
    if smoke:
        bs = min(bs, 8)
    train_loader = make_loader(train_ds, bs, True, int(dcfg.get("num_workers", 0)),
                               sampler=sampler)
    val_loader = make_loader(val_ds, bs, False, 0)

    model = build_downstream_model(mode_cfg, mode, num_classes=num_classes).to(device)
    inter_cfg = dcfg.get("inter_loss") if isinstance(dcfg.get("inter_loss"), dict) else None
    inter_on = mode == "baseline6" and bool((inter_cfg or {}).get("enable", False))
    centers = None
    if inter_on:
        feat_key = str(inter_cfg.get("feat", "z"))
        if str(inter_cfg.get("type", "center")) == "center":
            feat_dim = (int(model.head.in_features) if feat_key == "z"
                        else int(model.head.out_features))
            centers = torch.zeros(num_classes, feat_dim, device=device)
        print("inter_loss:", {"enable": True,
                              "type": str(inter_cfg.get("type", "center")),
                              "weight": float(inter_cfg.get("weight", 0.05)),
                              "feat": feat_key})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(dcfg.get("lr", 5e-4)),
                            weight_decay=float(dcfg.get("weight_decay", 1e-2)))
    epochs = 1 if smoke else int(dcfg.get("epochs", 60))
    total_steps = max(1, epochs * len(train_loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    best = -1.0
    best_metrics = {}
    best_epoch = 0
    stopped_epoch = 0
    step = 0
    patience = int(dcfg.get("patience", 15))
    min_epochs = int(dcfg.get("min_epochs", 0))
    stopper = EarlyStopper(patience=patience,
                           min_delta=float(dcfg.get("min_delta", 1e-4)), mode="min")
    log_path = out_dir / "train_log.jsonl"
    for epoch in range(epochs):
        model.train(); t0 = time.time(); run = 0.0; n = 0
        ce_run = 0.0; inter_run = 0.0
        for batch in train_loader:
            batch = _to_device(batch, device)
            loss, out = _batch_loss(model, mode, batch, loss_type, class_weights,
                                    inter_cfg=inter_cfg, centers=centers)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip = float(dcfg.get("grad_clip", 0.0))
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step(); sched.step()
            run += float(loss.detach()); n += 1; step += 1
            if inter_on:
                ce_run += float(out["ce_loss"]); inter_run += float(out["inter_loss"])
            if smoke and step >= 5:
                break
        val = evaluate(model, val_loader, mode, device,
                       max_batches=1 if smoke else int(dcfg.get("val_batches", 32)),
                       loss_type=loss_type)
        rec = {"epoch": epoch + 1, "train_loss": run / max(1, n),
               "val": val, "sec": round(time.time() - t0, 2)}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        extra = ""
        if inter_on:
            extra = " ce=%.4f inter=%.4f" % (ce_run / max(1, n), inter_run / max(1, n))
        print("epoch %d/%d loss=%.4f val_score=%.4f%s %s"
              % (epoch + 1, epochs, rec["train_loss"], val.get("score", -1), extra,
                 {k: round(v, 4) for k, v in val.items() if isinstance(v, float)}))
        f1 = float(val.get("macro_f1_fixed", val.get("macro_f1", val.get("score", -1))))
        if f1 > best:
            best = f1
            best_metrics = val
            best_epoch = epoch + 1
            torch.save(model.state_dict(), out_dir / "best.pt")
            save_json(out_dir / "best.json",
                      {"mode": mode, "epoch": best_epoch, "macro_f1_fixed": f1, **val})
        if not smoke and (epoch + 1) >= min_epochs:
            vloss = float(val.get("loss", float("nan")))
            if vloss == vloss and stopper.step(vloss, epoch + 1):
                stopped_epoch = epoch + 1
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"event": "early_stop", "epoch": stopped_epoch,
                                        "monitor": "val_loss", "best_f1": best,
                                        "best_epoch": best_epoch},
                                       ensure_ascii=False) + "\n")
                print("早停：val loss 连续 %d 轮无改善（best F1 epoch=%d, F1=%.4f）"
                      % (patience, best_epoch, best))
                break
        if smoke:
            break

    best_path = out_dir / "best.pt"
    if best_path.is_file():
        state = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
    test_ds = DownstreamDataset(data_dir, "test", mode,
                                label_set=str(dcfg.get("label_set", "all10")),
                                dominance=float(dcfg.get("dominance", 0.7)),
                                video_split=video_split)
    test = evaluate(model, make_loader(test_ds, bs, False, 0),
                    mode, device, max_batches=1 if smoke else 10**9,
                    loss_type=loss_type)
    save_json(out_dir / "test.json", {"mode": mode, **test})
    synth_info = synth_bank.summary() if synth_bank is not None else None
    save_json(out_dir / "config.json", {"mode": mode, "label_set": dcfg.get("label_set", "all10"),
                                        "num_classes": num_classes, "loss": loss_type,
                                        "video_split": video_split,
                                        "synth_bank": synth_info,
                                        "config": cfg, "mode_cfg": mode_cfg})
    return {"out_dir": str(out_dir), "mode": mode, "best": best_metrics,
            "test": test, "best_epoch": best_epoch, "stopped_epoch": stopped_epoch,
            "synth": synth_info}
