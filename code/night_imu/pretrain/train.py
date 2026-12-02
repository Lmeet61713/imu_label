# -*- coding: utf-8 -*-
"""预训练：MAE 训练/验证/checkpoint。"""
from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..config import ensure_dir, resolve_device, save_json, set_seed
from ..data.dataset import CorpusDataset, make_loader, take_subset
from ..data.npy import load_corpus
from ..early import EarlyStopper
from ..eval.metrics import masked_mse, per_channel_r2, r2
from ..models.factory import build_encoder
from ..models.mae import (MAE, make_patch_mask, make_partition_masks,
                          masked_loss, patch_any)
from ..preprocess.channels import (
    gravity_target_torch,
    hf_target_torch,
    normalize_x6_torch,
    prepare_masked_input,
)
from ..schema import N_PATCHES, PATCH
from .augment import augment_x6


def _autocast(device, enabled: bool):
    if enabled:
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _generator(device, seed: int):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


def _to_device(batch, device):
    return batch.to(device, non_blocking=True).float()


def _batch_loss(cfg, model, x6, mask, mean, std, win):
    pcfg = cfg["pretrain"]
    x9 = prepare_masked_input(x6, mask, mean, std, win)
    out = model(x9, mask)
    target = normalize_x6_torch(x6, mean, std)
    rec = masked_loss(out["rec"], target, mask)
    loss = rec
    grav_loss = 0.0
    hf_loss = 0.0
    wg = float(pcfg.get("aux_gravity", 0.0))
    if wg > 0:
        grav_t = gravity_target_torch(x6, win)
        gl = F.mse_loss(out["grav"], grav_t)
        grav_loss = float(gl.detach())
        loss = loss + wg * gl
    wh = float(pcfg.get("aux_hf", 0.0))
    if wh > 0:
        pm = patch_any(mask)
        hf_t = hf_target_torch(x6, win)
        if pm.any():
            hl = F.mse_loss(out["hf"][pm], hf_t[pm])
            hf_loss = float(hl.detach())
            loss = loss + wh * hl
    return loss, rec.detach(), out, grav_loss, hf_loss


def _n_mask_patches(pcfg: dict) -> int:
    """与 make_patch_mask 一致的名义遮挡 patch 数（用于日志）。"""
    ratio = float(pcfg.get("mask_ratio", 0.4))
    block = pcfg.get("mask_block", None)
    if block is None:
        return max(1, min(N_PATCHES, int(round(N_PATCHES * ratio))))
    block = max(1, min(N_PATCHES, int(block)))
    n_blocks = max(1, int(round(N_PATCHES * ratio / block)))
    n_blocks = max(1, min(n_blocks, N_PATCHES // block))
    return min(N_PATCHES, block * n_blocks)


def _grad_norm(module) -> float:
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().float().pow(2).sum())
    return total ** 0.5


@torch.no_grad()
def evaluate(cfg, model, loader, mean, std, device, win, max_batches=None):
    model.eval()
    gen = _generator(device, 1234)
    pcfg = cfg["pretrain"]
    ratio = float(pcfg.get("mask_ratio", 0.4))
    mask_mode = str(pcfg.get("mask_mode", "random")).lower()
    mask_block = pcfg.get("mask_block", None)
    preds, targets, masks = [], [], []
    g_err = hf_err = 0.0
    g_n = hf_n = 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= int(max_batches):
            break
        x6 = _to_device(batch, device)
        if mask_mode == "partition3":
            batch_masks = make_partition_masks(
                x6.shape[0], device=device, generator=gen, phase="fixed")
        else:
            batch_masks = [make_patch_mask(x6.shape[0], ratio=ratio,
                                           device=device, generator=gen,
                                           block=mask_block)]
        target = normalize_x6_torch(x6, mean, std)
        gt = gravity_target_torch(x6, win)
        hf_t = hf_target_torch(x6, win)
        for mask in batch_masks:
            x9 = prepare_masked_input(x6, mask, mean, std, win)
            out = model(x9, mask)
            preds.append(out["rec"].detach().float().cpu())
            targets.append(target.detach().float().cpu())
            masks.append(mask.detach().cpu())
            g_err += float(((out["grav"] - gt) ** 2).sum())
            g_n += int(gt.numel())
            pm = patch_any(mask)
            if pm.any():
                hf_err += float(((out["hf"][pm] - hf_t[pm]) ** 2).sum())
                hf_n += int(pm.sum())
    if not preds:
        return {"masked_mse": float("nan"), "r2": float("nan"),
                "per_channel_r2": [], "n_positions": 0,
                "gravity_mse": float("nan"), "hf_mse": float("nan")}
    pred = torch.cat(preds)
    tgt = torch.cat(targets)
    msk = torch.cat(masks)
    res = {
        "masked_mse": masked_mse(pred, tgt, msk),
        "r2": r2(pred, tgt, msk),
        "per_channel_r2": per_channel_r2(pred, tgt, msk),
        "n_positions": int(msk.sum()),
        "gravity_mse": float(g_err / max(1, g_n)),
        "hf_mse": float(hf_err / max(1, hf_n)),
    }
    if mask_mode == "partition3":
        bounds = [(0, 40), (40, 80), (80, 120)]
        res["per_region_r2"] = []
        for a, b in bounds:
            sub = torch.zeros_like(msk)
            sub[:, a:b] = msk[:, a:b]
            res["per_region_r2"].append(float(r2(pred, tgt, sub)) if sub.any() else float("nan"))
    return res


def train(cfg: dict, smoke: bool = False) -> dict:
    set_seed(int(cfg.get("seed", 42)))
    require_cuda = bool(cfg.get("require_cuda", True)) and not smoke
    device = resolve_device(cfg.get("device", "cuda"), require_cuda=require_cuda)
    data = cfg["data"]
    pcfg = cfg["pretrain"]
    win = int(data.get("gravity_win", 61))

    d = load_corpus(data["out_dir"])
    stats = d["stats"]
    mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device)
    std = torch.tensor(stats["std"], dtype=torch.float32, device=device)

    train_ds = CorpusDataset(data["out_dir"], "train")
    val_ds = CorpusDataset(data["out_dir"], "val")
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("train/val 为空：train=%d val=%d" % (len(train_ds), len(val_ds)))
    if smoke:
        train_ds = take_subset(train_ds, 32)
        val_ds = take_subset(val_ds, 16)

    bs = int(pcfg.get("batch_size", 256))
    if smoke:
        bs = min(bs, len(train_ds))
    train_loader = make_loader(train_ds, bs, True, int(pcfg.get("num_workers", 0)))
    val_loader = make_loader(val_ds, bs, False, 0)

    model_cfg = cfg["model"]
    encoder_name = str(model_cfg.get("encoder", "tcn"))
    encoder = build_encoder(
        encoder_name,
        in_ch=int(model_cfg.get("in_ch", 10)),
        width=int(model_cfg.get("width", 64)),
        blocks=int(model_cfg.get("blocks", 5)),
        kernel=int(model_cfg.get("kernel", 3)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        nhead=int(model_cfg.get("nhead", 4)),
        tf_layers=int(model_cfg.get("tf_layers", 2)),
        ff_mult=int(model_cfg.get("ff_mult", 4)),
        cbam_reduction=int(model_cfg.get("cbam_reduction", 16)),
        cbam_kernel=int(model_cfg.get("cbam_kernel", 7)),
    )
    model = MAE(encoder=encoder).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("encoder=%s  RF=%s" % (encoder_name, getattr(encoder, "receptive_field", "?")))

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(pcfg.get("lr", 1e-3)),
        weight_decay=float(pcfg.get("weight_decay", 1e-2)),
    )
    epochs = 1 if smoke else int(pcfg.get("epochs", 80))
    total_steps = max(1, epochs * max(1, len(train_loader)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    use_amp = bool(pcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = _generator(device, int(cfg.get("seed", 42)) + 1)
    ratio = float(pcfg.get("mask_ratio", 0.4))
    mask_mode = str(pcfg.get("mask_mode", "random")).lower()
    mask_block = pcfg.get("mask_block", None)
    partition_phase = str(pcfg.get("partition_phase", "fixed"))
    grad_clip = float(pcfg.get("grad_clip", 0.0))
    aug_cfg = pcfg.get("augment", {}) or {}
    wg = float(pcfg.get("aux_gravity", 0.0))
    wh = float(pcfg.get("aux_hf", 0.0))

    out_dir = ensure_dir(cfg["out_dir"])
    log_path = Path(out_dir) / "train_log.jsonl"
    save_json(Path(out_dir) / "config.json", cfg)  # 供实时报告尽早读到数据源
    best = float("inf")
    best_epoch = -1
    step = 0
    patience = int(pcfg.get("patience", 12))
    stop_min_delta = float(pcfg.get("min_delta", 1e-4))
    use_early = bool(pcfg.get("early_stop", False))
    stopper = (EarlyStopper(patience=patience, min_delta=stop_min_delta, mode="min")
               if use_early else None)
    stopped_epoch = 0
    print("device=%s  params=%d  train=%d  val=%d  bs=%d  epochs=%d  early_stop=%s"
          % (device, n_params, len(train_ds), len(val_ds), bs, epochs, use_early))
    print("mask: ratio=%.2f n_mask_patches=%d patch=%d block=%s"
          % (ratio, _n_mask_patches(pcfg), PATCH, mask_block))

    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        run_loss = 0.0
        run_rec = 0.0
        run_grav = 0.0
        run_hf = 0.0
        n_batches = 0
        for batch in train_loader:
            x6 = _to_device(batch, device)
            x6 = augment_x6(x6, aug_cfg, generator=gen)
            if mask_mode == "partition3":
                masks = make_partition_masks(
                    x6.shape[0], device=device, generator=gen,
                    phase=partition_phase)
            else:
                masks = [make_patch_mask(x6.shape[0], ratio=ratio,
                                         device=device, generator=gen,
                                         block=mask_block)]
            opt.zero_grad(set_to_none=True)
            batch_loss = 0.0
            batch_rec = 0.0
            batch_grav = 0.0
            batch_hf = 0.0
            for mask in masks:
                with _autocast(device, use_amp):
                    loss, rec, _, grav_l, hf_l = _batch_loss(
                        cfg, model, x6, mask, mean, std, win)
                loss = loss / len(masks)
                scaler.scale(loss).backward()
                batch_loss += float(loss.detach())
                batch_rec += float(rec) / len(masks)
                batch_grav += grav_l / len(masks)
                batch_hf += hf_l / len(masks)
            if grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += batch_loss
            run_rec += batch_rec
            run_grav += batch_grav
            run_hf += batch_hf
            n_batches += 1
            step += 1
            if smoke and step >= 5:
                break
        val = evaluate(cfg, model, val_loader, mean, std, device, win,
                       max_batches=int(pcfg.get("val_batches", 32)))
        rec_row = {
            "epoch": epoch + 1,
            "step": step,
            "train_loss": run_loss / max(1, n_batches),
            "rec_loss": run_rec / max(1, n_batches),
            "grav_loss": run_grav / max(1, n_batches),
            "hf_loss": run_hf / max(1, n_batches),
            "val": val,
            "lr": float(sched.get_last_lr()[0]),
            "sec": round(time.time() - t0, 2),
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec_row, ensure_ascii=False) + "\n")
        print("epoch %d/%d loss=%.4f rec=%.4f grav=%.4f hf=%.4f "
              "val_mse=%.4f r2=%.4f (%.1fs)"
              % (epoch + 1, epochs, rec_row["train_loss"],
                 rec_row["rec_loss"], rec_row["grav_loss"],
                 rec_row["hf_loss"], val["masked_mse"], val["r2"],
                 rec_row["sec"]))
        if epoch == 0:
            if wg > 0:
                print("epoch 1 gravity_head grad_norm=%.4e" % _grad_norm(model.gravity_head))
            if wh > 0:
                print("epoch 1 hf_head grad_norm=%.4e" % _grad_norm(model.hf_head))
        if val["masked_mse"] < best:
            best = val["masked_mse"]
            best_epoch = epoch + 1
            torch.save(model.encoder.state_dict(), Path(out_dir) / "encoder.pt")
            torch.save(model.state_dict(), Path(out_dir) / "model.pt")
            save_json(Path(out_dir) / "best.json",
                      {"epoch": best_epoch, **val,
                       "rec_loss": rec_row["rec_loss"],
                       "grav_loss": rec_row["grav_loss"],
                       "hf_loss": rec_row["hf_loss"]})
        if stopper is not None and not smoke and stopper.step(val["masked_mse"], epoch + 1):
            stopped_epoch = epoch + 1
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"event": "early_stop", "epoch": stopped_epoch,
                                    "best_epoch": best_epoch,
                                    "best_masked_mse": best},
                                   ensure_ascii=False) + "\n")
            print("早停：连续 %d 轮无改善（best epoch=%d, val_mse=%.4f）"
                  % (patience, best_epoch, best))
            break
        if smoke:
            break

    save_json(Path(out_dir) / "config.json", cfg)
    save_json(Path(out_dir) / "stats.json", stats)
    print("best epoch=%d val_mse=%.4f -> %s"
          % (best_epoch, best, Path(out_dir) / "encoder.pt"))
    return {"out_dir": str(out_dir), "best_epoch": best_epoch,
            "best_masked_mse": best, "device": str(device),
            "params": n_params, "stopped_epoch": stopped_epoch,
            "patience": patience}
