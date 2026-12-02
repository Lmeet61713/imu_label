# -*- coding: utf-8 -*-
"""④ 页批量推理后端：一次加载模型，遍历一个 txt 文件夹里的全部 txt。

由 GUI 以 DL2027 子进程调用（GUI 进程本身不带 torch）。
输入是「任意含 win_*.txt 的文件夹」，工程目录/原表自动推断：
  - 文件夹名为 labels_txt  → 工程目录取其父目录；
  - 原表优先 <工程>/index_meta.json 的 data.path，其次 --data-csv / session_norm.csv；
  - 小视频按 <工程>/video/win_%06d.mp4 对应（GUI 侧负责播放）。
输出写到 --out-dir（默认 <工程>/batch_infer/），不写回 txt、不碰训练产物。

用法：
  python batch_infer.py --txt-dir <工程/labels_txt> --run-config <.../config.json> \
      --device cuda --out-dir <工程/batch_infer>
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from night_imu.data.downstream import extract_window       # noqa: E402
from night_imu.labels import (                              # noqa: E402
    TARGET_LABEL_SETS, map_labels, split_labels,
)
from night_imu.preprocess.channels import to_physical      # noqa: E402
from night_imu.preprocess.sessions import read_session     # noqa: E402
from night_imu.downstream import registry                  # noqa: E402
from night_imu.downstream.infer import (                   # noqa: E402
    InferError, load_model_input, _load_json, _resolve_device,
)
from night_imu.downstream.model import build_downstream_model  # noqa: E402


def _txt_fields(path):
    d = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if "=" in line:
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip()
    return d


def _log(msg):
    print(msg, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="④ 页批量推理（一次加载模型跑全部 txt）")
    ap.add_argument("--txt-dir", default="", help="含 win_*.txt 的文件夹（批量模式）")
    ap.add_argument("--project", default="", help="工程目录（兼容旧调用；未给则从 txt-dir 推断）")
    ap.add_argument("--run-config", required=True, help="下游 run 的 config.json")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    ap.add_argument("--out-dir", default="", help="输出目录（默认 <工程>/batch_infer）")
    ap.add_argument("--out-csv", default="", help="逐窗预测 CSV（覆盖默认路径）")
    ap.add_argument("--out-json", default="", help="汇总 JSON（覆盖默认路径）")
    ap.add_argument("--progress", default="", help="进度 JSON（GUI 轮询）")
    ap.add_argument("--data-csv", default="", help="显式指定原始会话表（覆盖 index_meta）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 窗（调试）")
    args = ap.parse_args(argv)

    # ---------- txt 文件夹 / 工程目录 / 输出目录推断 ----------
    if args.txt_dir:
        labels_dir = Path(os.path.abspath(args.txt_dir))
    elif args.project:
        labels_dir = Path(os.path.abspath(args.project)) / "labels_txt"
    else:
        raise SystemExit("请给 --txt-dir 或 --project")
    if not labels_dir.is_dir():
        raise SystemExit("txt 文件夹不存在：%s" % labels_dir)
    project = (Path(os.path.abspath(args.project)) if args.project
               else labels_dir.parent)
    out_dir = (Path(os.path.abspath(args.out_dir)) if args.out_dir
               else project / "batch_infer")
    out_dir.mkdir(parents=True, exist_ok=True)

    txts = sorted(labels_dir.glob("win_*.txt"))
    if args.limit > 0:
        txts = txts[:args.limit]
    if not txts:
        raise SystemExit("没有可推理的 txt：%s" % labels_dir)

    # ---------- 原表（index_meta 优先，其次显式 --data-csv）----------
    mp = project / "index_meta.json"
    meta = _load_json(mp) if mp.is_file() else {}
    raw_csv = Path(args.data_csv) if args.data_csv else Path(
        (meta.get("data") or {}).get("path") or str(project / "session_norm.csv"))
    if not raw_csv.is_absolute():
        raw_csv = ROOT / raw_csv
    if not raw_csv.is_file():
        raise SystemExit("原始会话表不存在：%s（请用 --data-csv 指定）" % raw_csv)
    out_csv = Path(args.out_csv) if args.out_csv else out_dir / "predictions.csv"
    out_json = Path(args.out_json) if args.out_json else out_dir / "summary.json"
    out_rows = out_dir / "predictions.json"
    _log("txt 文件夹：%s（%d 个）· 工程：%s · 输出：%s"
         % (labels_dir, len(txts), project, out_dir))

    # ---------- 模型（只加载一次）----------
    entry = registry.describe_checkpoint(args.run_config, root=ROOT)
    if not entry["supported"]:
        raise SystemExit("checkpoint 不可用：%s" % (entry["warnings"] or ["不支持"]))
    ckpt = Path(args.checkpoint) if args.checkpoint else Path(entry["checkpoint"])
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    label_names = list(entry.get("label_names")
                       or TARGET_LABEL_SETS.get(entry["label_set"], []))
    num_classes = int(entry["num_classes"])
    if len(label_names) != num_classes:
        raise SystemExit("label_names 与 num_classes 不一致")
    in_ch = int(entry["in_ch"])

    if entry.get("deployed"):
        # 部署包槽位：DL(best.pt) / ML(random_forest.joblib) 统一由适配器给出 predict
        from night_imu.downstream import deployed
        mean, std, _gravity_win = deployed.stats_for(entry)
        predict, dev_warn, dev = deployed.build_predictor(entry, ckpt, args.device)
        _log("模型：部署槽位 %s / %s / %s / %s"
             % (entry["slot_key"], entry["kind"], entry["arch"], dev))
    else:
        stats = _load_json(entry["stats_path"]) if entry["stats_path"] else {}
        mean = np.asarray(stats["mean"], np.float32)
        std = np.asarray(stats["std"], np.float32)
        run_cfg = _load_json(entry["run_config"])
        mode_cfg = registry._mode_cfg(run_cfg)

        import torch
        dev, dev_warn = _resolve_device(args.device)
        model = build_downstream_model(mode_cfg, "baseline6", num_classes=num_classes)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(dev).eval()

        def predict(_x):
            with torch.no_grad():
                logits = model(torch.from_numpy(_x[None].astype(np.float32)).to(dev))["logits"]
                return torch.softmax(logits.float(), dim=1)[0].cpu().numpy()

        _log("模型：%s / %s / %s / %s" % (entry["run"], entry["fold"], entry["arch"], dev))

    t_ms, x_raw = read_session(raw_csv)
    x6 = to_physical(x_raw)
    _log("原表：%s（%d 行）；待推理 %d 窗" % (raw_csv.name, len(t_ms), len(txts)))

    rows = []
    fails = []
    t0 = time.time()
    for i, p in enumerate(txts):
        try:
            f = _txt_fields(p)
            a, b = int(f["row_start"]), int(f["row_end"])
            if not (0 <= a <= b < len(t_ms)):
                raise ValueError("行号越界 %d..%d / %d" % (a, b, len(t_ms)))
            xw = extract_window(t_ms, x6, a, b)
            x = load_model_input(xw, in_ch=in_ch, mean=mean, std=std)
            probs = predict(x)
            order = np.argsort(-probs)

            # 真值（GUI 表格要显示标签与「一致/不一致」）
            whole = map_labels(split_labels(f.get("whole") or ""), entry["label_set"])
            left = map_labels(split_labels(f.get("left") or ""), entry["label_set"])
            right = map_labels(split_labels(f.get("right") or ""), entry["label_set"])
            has_label = (f.get("has_label", "0") in ("1", "1.0", "True", "true")
                         or bool(whole or left or right))
            if str(f.get("mode")) == "split" and (left or right):
                gt_text = "左 %s / 右 %s" % ("、".join(left) or "—", "、".join(right) or "—")
                targets = left + right
            else:
                gt_text = "、".join(whole) if whole else ""
                targets = whole
            pred_name = label_names[int(order[0])]
            hit = int(pred_name in targets) if has_label else ""

            row = {
                "win_id": int(f.get("win_id", -1)),
                "txt": p.name,
                "video_name": f.get("video_name", ""),
                "t_start": f.get("t_start", ""),
                "t_end": f.get("t_end", ""),
                "quality": f.get("quality", ""),
                "n_rows": f.get("n_rows", ""),
                "pred": pred_name,
                "confidence": round(float(probs[int(order[0])]), 6),
                "top2": label_names[int(order[1])],
                "top2_p": round(float(probs[int(order[1])]), 6),
                "margin": round(float(probs[int(order[0])] - probs[int(order[1])]), 6),
                "has_label": int(bool(has_label)),
                "gt": gt_text,
                "hit": hit,
                "probs": {name: round(float(probs[k]), 6)
                          for k, name in enumerate(label_names)},
            }
            for k, name in enumerate(label_names):
                row["p_" + name] = round(float(probs[k]), 6)
            rows.append(row)
        except Exception as exc:
            fails.append({"txt": p.name, "error": str(exc)})
        if args.progress and (i + 1) % 25 == 0:
            _write_progress(args.progress, i + 1, len(txts), time.time() - t0)
        if (i + 1) % 200 == 0:
            _log("已推理 %d / %d（失败 %d）" % (i + 1, len(txts), len(fails)))

    elapsed = time.time() - t0
    rows.sort(key=lambda r: r["win_id"])
    _write_csv(out_csv, rows, label_names)
    summary = _summarize(rows, fails, elapsed, entry, dev, label_names,
                         meta, project, raw_csv)
    summary["out_dir"] = str(out_dir)
    summary["txt_dir"] = str(labels_dir)
    summary["predictions_json"] = str(out_rows)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    # GUI 直接读这个：每窗一行，含全类概率 probs / 真值 / 对错
    with open(out_rows, "w", encoding="utf-8") as fh:
        json.dump({"ok": True, "label_names": label_names,
                   "summary": summary, "rows": rows, "fails": fails},
                  fh, ensure_ascii=False, indent=1)
    if args.progress:
        _write_progress(args.progress, len(txts), len(txts), elapsed, done_flag=True)
    _log(json.dumps({"ok": True, "out_dir": str(out_dir),
                     "predictions_json": str(out_rows), **{k: summary[k] for k in
                     ("n_total", "n_ok", "n_fail", "class_counts",
                      "confidence_mean", "low_confidence", "elapsed_s")}},
                    ensure_ascii=False))
    return 0


def _write_progress(path, n_done, total, elapsed, done_flag=False):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"state": "done" if done_flag else "running", "done": n_done,
                   "total": total, "elapsed_s": round(elapsed, 1),
                   "eta_s": round((total - n_done) * elapsed / max(1, n_done), 1)},
                  f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _write_csv(path, rows, label_names):
    cols = ["win_id", "txt", "video_name", "t_start", "t_end", "quality", "n_rows",
            "pred", "confidence", "top2", "top2_p", "margin",
            "has_label", "gt", "hit"] + ["p_" + n for n in label_names]
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _summarize(rows, fails, elapsed, entry, dev, label_names, meta, project, raw_csv):
    n_ok = len(rows)
    conf = np.asarray([r["confidence"] for r in rows], np.float64) if rows else np.array([])
    class_counts = {}
    per_video = {}
    for r in rows:
        class_counts[r["pred"]] = class_counts.get(r["pred"], 0) + 1
        v = r["video_name"]
        per_video.setdefault(v, {"n": 0, "top": {}, "conf_sum": 0.0})
        per_video[v]["n"] += 1
        per_video[v]["top"][r["pred"]] = per_video[v]["top"].get(r["pred"], 0) + 1
        per_video[v]["conf_sum"] += r["confidence"]
    for v, d in per_video.items():
        d["mean_confidence"] = round(d.pop("conf_sum") / max(1, d["n"]), 4)
    low = [r for r in rows if r["confidence"] < 0.5]
    labeled = [r for r in rows if r.get("has_label")]
    hits = [r for r in labeled if str(r.get("hit")) == "1"]
    mean_probs = ({name: round(float(np.mean([r["probs"][name] for r in rows])), 4)
                   for name in label_names} if rows else {})
    return {
        "mode": "batch",
        "project": str(project),
        "raw_csv": str(raw_csv),
        "run": entry["run"], "fold": entry["fold"], "arch": entry["arch"],
        "label_set": entry["label_set"], "label_names": label_names,
        "checkpoint": str(entry["checkpoint"]),
        "device": str(dev),
        "window_sec": meta.get("window_sec"), "stride_sec": meta.get("stride_sec"),
        "n_total": len(rows) + len(fails), "n_ok": n_ok, "n_fail": len(fails),
        "fails": fails[:20],
        "class_counts": class_counts,
        "class_ratio": {k: round(v / max(1, n_ok), 4) for k, v in class_counts.items()},
        "confidence_mean": round(float(conf.mean()), 4) if n_ok else 0.0,
        "confidence_median": round(float(np.median(conf)), 4) if n_ok else 0.0,
        "confidence_min": round(float(conf.min()), 4) if n_ok else 0.0,
        "confidence_max": round(float(conf.max()), 4) if n_ok else 0.0,
        "low_confidence": len(low),
        "low_confidence_ratio": round(len(low) / max(1, n_ok), 4),
        "n_labeled": len(labeled),
        "n_hit": len(hits),
        "accuracy": round(len(hits) / max(1, len(labeled)), 4) if labeled else None,
        "mean_probs": mean_probs,
        "per_video": per_video,
        "elapsed_s": round(elapsed, 2),
        "note": "批量推理结果；域外数据的绝对数值不代表泛化精度。",
    }


if __name__ == "__main__":
    raise SystemExit(main())
