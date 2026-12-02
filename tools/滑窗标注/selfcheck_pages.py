# -*- coding: utf-8 -*-
"""④ 模型推理页 / ⑤ 训练日志页 离屏冒烟 + 截图（不弹窗、不写项目文件）。

用法（GUI 环境 = anaconda base，已含 PySide6）：

    set QT_QPA_PLATFORM=offscreen
    python tools\\滑窗标注\\selfcheck_pages.py --shots %TEMP%\\night_imu_preview

可选参数：
    --shots DIR     把截图写到该目录（页面4初始/结果、页面5三种样式、整窗）
    --skip-infer    只做构造/扫描，不跑真实推理（不依赖 DL2027）
    --timeout SEC   真实推理等待上限（默认 120 s）

退出码：0 = 全部通过；1 = 有失败项。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# 离屏平台默认找不到 Qt 字体目录（截图中文会变方块）；Windows 下指向系统字体
os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.dont_write_bytecode = True

from PySide6.QtWidgets import QApplication, QComboBox  # noqa: E402

import config        # noqa: E402
import ui_theme      # noqa: E402

TXT_1105 = os.path.join(config.WORKSPACE, "data", "annot", "20261105_103008",
                        "labels_txt", "win_000732.txt")
MODEL_1105 = os.path.join(config.WORKSPACE, "posttrain", "runs", "cv_five_v6",
                          "baseline_five_v6", "0007", "baseline6", "config.json")

_RESULTS: list[tuple[str, bool, str]] = []


def _check(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS.append((name, bool(ok), detail))
    print(("PASS  " if ok else "FAIL  ") + name + (("  — " + detail) if detail else ""))


def _pump(app: QApplication, seconds: float = 0.06) -> None:
    end = time.time() + max(0.0, seconds)
    while True:
        app.processEvents()
        if time.time() >= end:
            break
        time.sleep(0.01)


def _grab(widget, shots: str, name: str) -> None:
    if not shots:
        return
    try:
        os.makedirs(shots, exist_ok=True)
        path = os.path.join(shots, name)
        widget.grab().save(path)
        print("      screenshot:", path)
    except Exception as exc:
        print("      screenshot failed:", name, exc)


def _wait_infer(app: QApplication, tab, timeout: float) -> bool:
    """等 TabInfer 的后台推理线程结束（信号在事件循环里派发）。"""
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if not getattr(tab, "_running", False):
            return True
        time.sleep(0.02)
    return False


def _pick_honest_entry(tab) -> None:
    """给已加载的 txt 选「该视频是 test 的折」（页面通常会自动选，这里兜底）。"""
    try:
        from night_imu.downstream import registry
        entry = tab._current_entry()
        meta = tab._meta
        if entry is not None and meta and registry.fold_video_status(
                entry, meta.get("video_name", "")) == "honest":
            return
        video = (meta or {}).get("video_name", "")
        for group in getattr(tab, "_groups", []):
            for cand in group.get("entries", []):
                if registry.fold_video_status(cand, video) == "honest":
                    tab._select_entry(cand["id"])
                    return
    except Exception:
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", default="")
    ap.add_argument("--skip-infer", action="store_true")
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args(argv)

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(ui_theme.QSS)

    # ---------------------------------------------------------------- 整窗
    try:
        import main as gui_main
        win = gui_main.MainWindow()
        win.resize(1560, 980)
        win.show()
        _pump(app, 0.3)
        _check("MainWindow 构造", True)
        _check("5 个页签", win.tabs.count() == 5, "实际 %d" % win.tabs.count())
        _check("④ 页实例", isinstance(win.tab_infer, gui_main.tab_infer.TabInfer))
        _check("⑤ 页实例", isinstance(win.tab_history, gui_main.tab_history.TabHistory))
        _grab(win, args.shots, "main_5tabs.png")
    except Exception as exc:
        import traceback
        _check("MainWindow 构造", False, repr(exc))
        print(traceback.format_exc())
        return 1

    # ------------------------------------------------------- ⑤ 历史日志页
    hist = win.tab_history
    try:
        win.tabs.setCurrentIndex(4)
        _pump(app, 0.4)
        n = len(getattr(hist, "records", []) or [])
        _check("⑤ 页记录数 ≥40", n >= 40, "实际 %d" % n)
        _check("⑤ 页三种样式", hist.cb_style.count() == 3, "实际 %d" % hist.cb_style.count())
        for i in range(hist.cb_style.count()):
            hist.cb_style.setCurrentIndex(i)
            _pump(app, 0.25)
            key = str(hist.cb_style.itemData(i) or i)
            _grab(win, args.shots, "page5_%s.png" % key)
            _check("⑤ 样式切换：%s" % key, True)
        # 空折修正/旧口径重算的文案应出现在某个记录明细里：直接查 registry 数据契约
        from night_imu.downstream import registry
        recs = registry.discover_histories()
        v6 = [r for r in recs if r["kind"] == "downstream_cv"
              and r["title"].startswith("cv_five_v6 /")]
        ok = bool(v6) and v6[0]["real_folds"] == v6[0]["folds"] - 1
        _check("⑤ 空折修正（cv_five_v6 真实折=折数-1）", ok,
               "folds=%s real=%s" % (v6[0]["folds"], v6[0]["real_folds"]) if v6 else "缺记录")
        _check("⑤ 空折 note", bool(v6 and any("空折" in n for n in v6[0]["metric_notes"])))
        v5 = [r for r in recs if r["kind"] == "downstream_cv"
              and r["title"].startswith("cv_five_v5 /")]
        _check("⑤ 旧口径重算 note", bool(v5 and any("per_class_f1" in n for n in v5[0]["metric_notes"])))
        # 筛选：只留预训练
        idx = hist.cb_mode.findData("pretrain_only")
        if idx >= 0:
            hist.cb_mode.setCurrentIndex(idx)
            _pump(app, 0.25)
            _check("⑤ 筛选：仅预训练", all(r["kind"] == "pretrain" for r in hist._filtered),
                   "剩余 %d 条" % len(hist._filtered))
            hist.cb_mode.setCurrentIndex(0)
            _pump(app, 0.15)
    except Exception as exc:
        import traceback
        _check("⑤ 页冒烟", False, repr(exc))
        print(traceback.format_exc())

    # ------------------------------------------------------- ④ 推理页
    infer_tab = win.tab_infer
    try:
        win.tabs.setCurrentIndex(3)
        _pump(app, 0.3)
        _check("④ 页模型分组 ≥10", len(getattr(infer_tab, "_groups", [])) >= 10,
               "实际 %d" % len(getattr(infer_tab, "_groups", [])))
        _check("④ 页 txt 存在", os.path.isfile(TXT_1105), TXT_1105)
        infer_tab.load_txt(TXT_1105, user=False)
        _pump(app, 0.3)
        _check("④ 页解析 txt", bool(getattr(infer_tab, "_meta", None)),
               "win_id=%s" % (getattr(infer_tab, "_meta", {}) or {}).get("win_id"))
        _grab(win, args.shots, "page4_initial.png")
        if not args.skip_infer:
            _pick_honest_entry(infer_tab)
            _pump(app, 0.2)
            entry = infer_tab._current_entry()
            _check("④ 页选中 checkpoint", entry is not None,
                   (entry or {}).get("checkpoint", ""))
            if entry is None:
                raise RuntimeError("没有可用 checkpoint")
            infer_tab.start_infer()
            finished = _wait_infer(app, infer_tab, args.timeout)
            _check("④ 页推理线程结束", finished, "超时 %.0fs" % args.timeout)
            _pump(app, 0.3)
            result = getattr(infer_tab, "_last_result", None)
            ok = isinstance(result, dict) and result.get("ok") \
                and (result.get("prediction") or {}).get("label")
            _check("④ 页推理结果", bool(ok),
                   ("pred=%s conf=%.3f" % (result["prediction"]["label"],
                                           result["prediction"]["confidence"])) if ok else "")
            if ok:
                w = result.get("window") or {}
                chk = w.get("checks") or {}
                _check("④ 页窗口校验（n_rows/slots）",
                       bool(chk.get("n_rows_ok")) and bool(chk.get("slots_ok")),
                       "raw=%s" % w.get("raw_csv", ""))
                _grab(win, args.shots, "page4_result.png")
    except Exception as exc:
        import traceback
        _check("④ 页冒烟", False, repr(exc))
        print(traceback.format_exc())

    # 不调用 win.close()：避免写 _settings.json；直接释放
    try:
        win.hide()
        win.deleteLater()
        _pump(app, 0.1)
    except Exception:
        pass

    failed = [r for r in _RESULTS if not r[1]]
    print("\n==== %d 项检查：%d 通过 / %d 失败 ====" %
          (len(_RESULTS), len(_RESULTS) - len(failed), len(failed)))
    if args.shots:
        print("截图目录：", args.shots)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
