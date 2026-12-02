# -*- coding: utf-8 -*-
"""两阶段 HTML 报告：预训练损失/指标 + 下游逐视频 CV 指标。

单文件输出，图表以 base64 内嵌，不依赖外网。训练中可由
`scripts/report_watch.py` 定时重写（带 meta refresh）。
"""
from __future__ import annotations

import base64
import html
import io
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
CSS = """
body{font-family:"Segoe UI","Microsoft YaHei",sans-serif;margin:24px;background:#f6f7f9;color:#1b1f24}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:26px 0 8px;border-left:4px solid #2f7cf6;padding-left:8px}
.sub{color:#5b6472;font-size:13px;margin-bottom:16px}
.cards{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}
.card{background:#fff;border:1px solid #dfe3e8;border-radius:8px;padding:10px 14px;min-width:150px}
.card .k{color:#6b7280;font-size:12px}.card .v{font-size:18px;font-weight:600;margin-top:2px}
table{border-collapse:collapse;background:#fff;font-size:13px;margin:8px 0}
th,td{border:1px solid #dfe3e8;padding:5px 9px;text-align:left} th{background:#eef3ff}
tr:nth-child(even) td{background:#fafbfc}
img{max-width:100%;border:1px solid #e3e6ea;border-radius:6px;background:#fff;margin:6px 0}
.tag{display:inline-block;background:#fff3cd;color:#7a5b00;border:1px solid #ffe08a;
     border-radius:4px;padding:1px 7px;font-size:12px;margin-left:8px}
.small{color:#6b7280;font-size:12px}
code{background:#eef1f4;padding:1px 4px;border-radius:3px}
"""


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _img(fig, alt=""):
    return '<img alt="%s" src="data:image/png;base64,%s">' % (html.escape(alt), _b64(fig))


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _read_jsonl(path):
    out = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    return out


def _table(headers, rows):
    parts = ["<table><thead><tr>"]
    parts += ["<th>%s</th>" % html.escape(str(h)) for h in headers]
    parts.append("</tr></thead><tbody>")
    for r in rows:
        parts.append("<tr>" + "".join("<td>%s</td>" % html.escape(str(c)) for c in r) + "</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def _cards(items):
    out = ['<div class="cards">']
    for k, v in items:
        out.append('<div class="card"><div class="k">%s</div><div class="v">%s</div></div>'
                   % (html.escape(str(k)), html.escape(str(v))))
    out.append("</div>")
    return "".join(out)


def _page(title, body, done=True, live_seconds=15):
    refresh = ""
    if not done:
        refresh = '<meta http-equiv="refresh" content="%d">' % int(live_seconds)
    return ("<!DOCTYPE html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
            "%s<title>%s</title><style>%s</style></head><body>%s"
            "<p class=\"small\">生成时间：%s</p></body></html>"
            % (refresh, html.escape(title), CSS, body,
               datetime.now().strftime("%Y-%m-%d %H:%M:%S")))


def _float(x, nd=4):
    try:
        return ("%." + str(nd) + "f") % float(x)
    except (TypeError, ValueError):
        return "-"


# ------------------------------------------------------------------ 预训练
def render_pretrain(run_dir, out_html, done=True, live_seconds=15):
    run_dir = Path(run_dir)
    out_html = Path(out_html)
    cfg = _read_json(run_dir / "config.json") or {}
    best = _read_json(run_dir / "best.json") or {}
    rows = _read_jsonl(run_dir / "train_log.jsonl")
    epochs = [r for r in rows if isinstance(r.get("val"), dict)]
    events = [r for r in rows if r.get("event")]

    body = ['<h1>预训练报告（MAE）<span class="tag">AI 先行版</span></h1>']
    body.append('<div class="sub">%s</div>' % html.escape(str(run_dir)))
    if not epochs:
        body.append("<p>等待 <code>train_log.jsonl</code> …</p>")
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(_page("预训练报告", "".join(body), done=done,
                                  live_seconds=live_seconds), encoding="utf-8")
        return out_html

    last = epochs[-1]["val"]
    stop_ev = next((e for e in events if e.get("event") == "early_stop"), None)
    body.append(_cards([
        ("最佳 epoch", best.get("epoch", "-")),
        ("val masked MSE", _float(best.get("masked_mse", last.get("masked_mse")))),
        ("val R²", _float(best.get("r2", last.get("r2")))),
        ("gravity MSE", _float(best.get("gravity_mse", last.get("gravity_mse")))),
        ("hf MSE", _float(best.get("hf_mse", last.get("hf_mse")))),
        ("训练轮数", len(epochs)),
    ]))
    pre = cfg.get("pretrain", {}) or {}
    use_early = bool(pre.get("early_stop", False))
    if stop_ev:
        body.append('<p class="small">早停：第 %s 轮停止（best epoch=%s）</p>'
                    % (stop_ev.get("epoch"), stop_ev.get("best_epoch")))
    elif use_early:
        body.append('<p class="small">早停：未触发（跑满 %d 轮）</p>' % len(epochs))
    else:
        body.append('<p class="small">无早停：固定跑满 %d 轮（余弦退火按总轮数排程）</p>'
                    % len(epochs))
    if use_early and pre.get("patience"):
        body.append('<p class="small">patience=%s，min_delta=%s</p>'
                    % (pre.get("patience"), pre.get("min_delta")))

    plt = _mpl()
    ep = [r.get("epoch") for r in epochs]
    tr = [float(r.get("train_loss", np.nan)) for r in epochs]
    vm = [float(r.get("val", {}).get("masked_mse", np.nan)) for r in epochs]
    vr = [float(r.get("val", {}).get("r2", np.nan)) for r in epochs]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    axes[0].plot(ep, tr, color="#2f7cf6")
    axes[0].set_title("train loss"); axes[0].set_xlabel("epoch"); axes[0].grid(alpha=.25)
    axes[1].plot(ep, vm, color="#ef6c00")
    axes[1].set_title("val masked MSE"); axes[1].set_xlabel("epoch"); axes[1].grid(alpha=.25)
    axes[2].plot(ep, vr, color="#2e7d32")
    axes[2].set_title("val R²"); axes[2].set_xlabel("epoch"); axes[2].grid(alpha=.25)
    if best.get("epoch"):
        for ax in axes:
            ax.axvline(int(best["epoch"]), color="#9e9e9e", ls="--", lw=1)
    body.append("<h2>训练曲线</h2>" + _img(fig, "pretrain curves"))

    r2s = best.get("per_channel_r2") or last.get("per_channel_r2") or []
    if r2s:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.bar(CHANNELS[:len(r2s)], [float(x) for x in r2s], color="#2f7cf6")
        ax.axhline(0, color="#666", lw=.8)
        ax.set_title("best 逐通道 R²"); ax.grid(alpha=.25, axis="y")
        body.append(_img(fig, "per channel r2"))
        body.append(_table(["channel", "R²"],
                           [[c, _float(v, 3)] for c, v in zip(CHANNELS, r2s)]))

    corpus_dir = (cfg.get("data") or {}).get("out_dir")
    audit = _read_json(Path(corpus_dir) / "audit.json") if corpus_dir else None
    body.append("<h2>数据构成</h2>")
    if audit:
        body.append(_cards([
            ("语料窗数", audit.get("n_windows", "-")),
            ("会话数", audit.get("n_sessions", "-")),
            ("train", (audit.get("split_counts") or {}).get("train", "-")),
            ("val", (audit.get("split_counts") or {}).get("val", "-")),
            ("排除已标窗", audit.get("n_excluded_labeled", "-")),
            ("11/05 未标窗", audit.get("n_1105_windows", "-")),
        ]))
        per = audit.get("per_source") or audit.get("per_session") or {}
        body.append(_table(["source / session", "windows"],
                           [[k, v] for k, v in per.items()]))
    else:
        body.append("<p class=\"small\">未找到 corpus audit.json</p>")

    body.append("<h2>best 指标</h2>")
    body.append(_table(["metric", "value"], [
        ["epoch", best.get("epoch", "-")],
        ["masked_mse", _float(best.get("masked_mse"))],
        ["r2", _float(best.get("r2"))],
        ["gravity_mse", _float(best.get("gravity_mse"))],
        ["hf_mse", _float(best.get("hf_mse"))],
        ["n_positions", best.get("n_positions", "-")],
    ]))
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(_page("预训练报告", "".join(body), done=done,
                              live_seconds=live_seconds), encoding="utf-8")
    return out_html


# ------------------------------------------------------------------ 下游 CV
def _load_cv(cv_dir: Path):
    summary = _read_json(cv_dir / "cv_summary.json")
    logs, folds = {}, {}
    for p in sorted(cv_dir.glob("*/baseline6/train_log.jsonl")):
        short = p.parent.parent.name
        logs[short] = _read_jsonl(p)
    for p in sorted(cv_dir.glob("*/fold.json")):
        rec = _read_json(p)
        if rec:
            folds[p.parent.name] = rec
    return summary, logs, folds


def _cn_matrix(cm):
    if not cm:
        return []
    n = len(cm)
    tp = [int(cm[i][i]) for i in range(n)]
    support = [sum(int(cm[i][j]) for j in range(n)) for i in range(n)]
    pred = [sum(int(cm[i][j]) for i in range(n)) for j in range(n)]
    out = []
    for i in range(n):
        p = tp[i] / pred[i] if pred[i] else 0.0
        r = tp[i] / support[i] if support[i] else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        out.append((support[i], p, r, f))
    return out


def render_cv(cv_dir, out_html, done=True, compare_v4=None, live_seconds=15):
    cv_dir = Path(cv_dir)
    out_html = Path(out_html)
    summary, logs, folds = _load_cv(cv_dir)

    body = ['<h1>下游 CV 报告（%s）<span class="tag">AI 先行版</span></h1>'
            % html.escape(str((summary or {}).get("label_set", "unknown")))]
    body.append('<div class="sub">%s</div>' % html.escape(str(cv_dir)))
    if not summary and not folds:
        body.append("<p>等待第一折完成 …</p>")
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(_page("下游 CV 报告", "".join(body), done=done,
                                  live_seconds=live_seconds), encoding="utf-8")
        return out_html

    recs = summary.get("folds") if summary else list(folds.values())
    recs = sorted(recs, key=lambda r: int(r.get("fold", 0)))
    done_folds = [r for r in recs if isinstance(r.get("test"), dict) and "macro_f1" in r["test"]]
    f1s = [float(r["test"]["macro_f1"]) for r in done_folds]
    ns = [int(r.get("test_support") or 0) for r in done_folds]
    fixed = []
    for r in done_folds:
        t = r["test"]
        fixed.append(float(t["macro_f1_fixed"]) if "macro_f1_fixed" in t
                     else float(np.mean(t.get("per_class_f1") or [0.0])))
    fixed_mean = summary.get("test_macro_f1_fixed_mean") if summary else None
    if fixed_mean is None:
        fixed_mean = float(np.mean(fixed)) if fixed else 0.0
    fixed_std = summary.get("test_macro_f1_fixed_std") if summary else None
    if fixed_std is None:
        fixed_std = float(np.std(fixed)) if fixed else 0.0
    fixed_weighted = summary.get("fixed_support_weighted_macro_f1") if summary else None
    if fixed_weighted is None:
        fixed_weighted = (float(np.average(fixed, weights=ns))
                          if fixed and sum(ns) else 0.0)
    body.append(_cards([
        ("已完成折数", "%d / %s" % (len(done_folds), summary.get("n_folds", len(recs)) if summary else len(recs))),
        ("fixed macro-F1 均值", _float(fixed_mean)),
        ("fixed 标准差", _float(fixed_std)),
        ("fixed 加权（按窗）", _float(fixed_weighted)),
        ("present-only 均值", _float(summary.get("test_macro_f1_mean")) if summary else "-"),
        ("测试窗合计", summary.get("total_test_samples", "-") if summary else sum(ns)),
    ]))
    body.append('<p class="small">口径：<b>fixed macro-F1</b> = 五类/六类固定类别集，缺失类按 F1=0 计入，'
                '跨折可比；present-only 是旧口径（只平均该视频出现过的类），仅作参考；'
                '加权按每折测试窗数。</p>')
    if not done:
        body.append('<p class="small">训练中：每 %d 秒自动刷新</p>' % int(live_seconds))

    # 曲线
    plt = _mpl()
    if logs:
        shorts = sorted(logs.keys())
        cols = 4
        rows = int(np.ceil(len(shorts) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 2.6 * rows), squeeze=False)
        for ax, short in zip(axes.flat, shorts):
            log = [r for r in logs[short] if "val" in r]
            if not log:
                ax.axis("off"); continue
            e = [r["epoch"] for r in log]
            tr = [float(r.get("train_loss", np.nan)) for r in log]
            vf = [float(r.get("val", {}).get("macro_f1", np.nan)) for r in log]
            ax.plot(e, tr, color="#2f7cf6", lw=1.2)
            ax.set_ylabel("loss", color="#2f7cf6", fontsize=8)
            ax2 = ax.twinx()
            ax2.plot(e, vf, color="#ef6c00", lw=1.2)
            ax2.set_ylabel("val F1", color="#ef6c00", fontsize=8)
            rec = folds.get(short) or next((r for r in recs if r.get("test_short") == short), None)
            be = (rec or {}).get("best_epoch")
            if be:
                ax.axvline(int(be), color="#9e9e9e", ls="--", lw=1)
            ax.set_title("%s (n=%s)" % (short, (rec or {}).get("test_support", "-")), fontsize=9)
            ax.tick_params(labelsize=7); ax2.tick_params(labelsize=7)
            ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(shorts):]:
            ax.axis("off")
        fig.suptitle("逐折训练损失（蓝）与 val macro-F1（橙）", fontsize=11)
        body.append("<h2>逐折曲线</h2>" + _img(fig, "fold curves"))

    # 逐视频表
    body.append("<h2>逐视频结果</h2>")
    rows = []
    for r in recs:
        t = r.get("test") or {}
        fx = t.get("macro_f1_fixed", None)
        if fx is None:
            pcf = t.get("per_class_f1") or [0.0]
            fx = float(np.mean(pcf))
        rows.append([
            r.get("fold", "-"), r.get("test_short", "-"), r.get("test_support", "-"),
            _float(fx), _float(t.get("macro_f1", t.get("score"))), _float(t.get("micro_f1")),
            _float(t.get("exact_match")), r.get("val_short", "-") + "(%s)" % r.get("val_reason", ""),
            r.get("best_epoch", "-"), r.get("stopped_epoch") or "跑满",
        ])
    body.append(_table(["fold", "test", "support", "fixed macro-F1", "present-only", "micro-F1",
                        "exact", "val", "best ep", "stopped ep"], rows))

    # 混淆矩阵 + 逐类
    cm = (summary or {}).get("pooled_confusion")
    if cm:
        n = len(cm)
        names = list((summary or {}).get("label_names") or
                     ["站", "侧躺", "坐", "走", "跑", "跳"])[:n]
        if len(names) < n:
            names += ["c%d" % i for i in range(len(names), n)]
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        ax.imshow(np.asarray(cm), cmap="Blues")
        ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=30)
        ax.set_yticks(range(n)); ax.set_yticklabels(names)
        ax.set_xlabel("pred"); ax.set_ylabel("true"); ax.set_title("池化混淆矩阵")
        for i in range(n):
            for j in range(n):
                ax.text(j, i, str(cm[i][j]), ha="center", va="center", fontsize=8)
        body.append("<h2>混淆矩阵与逐类指标</h2>" + _img(fig, "confusion"))
        stats = _cn_matrix(cm)
        body.append(_table(["class", "support", "precision", "recall", "F1"],
                           [[nm, s, _float(p, 3), _float(rr, 3), _float(f, 3)]
                            for nm, (s, p, rr, f) in zip(names, stats)]))

    # 配置
    body.append("<h2>训练配置</h2>")
    if summary:
        body.append(_table(["item", "value"], [
            ["label_set", summary.get("label_set")],
            ["folds", summary.get("n_folds")],
            ["max epochs", summary.get("epochs_max")],
            ["patience", summary.get("patience")],
            ["min val support", summary.get("min_val_support")],
            ["macro-F1 rule", summary.get("macro_f1_rule", "fixed-class macro-F1")],
            ["augment", json.dumps(summary.get("augment"), ensure_ascii=False)],
            ["rule", summary.get("cv_rule")],
        ]))

    # v4 对比
    if compare_v4 and Path(compare_v4).is_file():
        old = _read_json(compare_v4)
        if old:
            old_fixed = []
            for f in old.get("folds", []):
                t = f.get("test") or {}
                pcf = t.get("per_class_f1") or [0.0]
                old_fixed.append(float(np.mean(pcf)))
            body.append("<h2>与 v4 对比（fixed macro-F1）</h2>")
            body.append(_table(["run", "folds", "fixed mean", "fixed std", "fixed weighted", "present-only mean"], [
                ["v4（旧 val 规则）", old.get("n_folds"),
                 _float(np.mean(old_fixed)) if old_fixed else "-",
                 _float(np.std(old_fixed)) if old_fixed else "-", "-",
                 _float(old.get("test_macro_f1_mean"))],
                ["v5（本次）", summary.get("n_folds") if summary else "-",
                 _float(fixed_mean), _float(fixed_std), _float(fixed_weighted),
                 _float(summary.get("test_macro_f1_mean")) if summary else "-"],
            ]))
            body.append('<p class="small">v4 各折 present-only：%s</p>'
                        % ", ".join(_float(float(f["test"].get("macro_f1", f["test"].get("score", 0))), 3)
                                    for f in old.get("folds", [])))

    body.append('<p class="small">样本量小、跨视频域偏移大；0005/0006 测试窗极少，'
                '均值必须与 support 一起看。本报告为 AI 先行版，不作最终结论。</p>')
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(_page("下游 CV 报告", "".join(body), done=done,
                              live_seconds=live_seconds), encoding="utf-8")
    return out_html
