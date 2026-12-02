# -*- coding: utf-8 -*-
"""无 GUI 批量切片：按索引切一段 2 秒片，控制台输出进度/平均耗时。

用法：
  python 滑窗标注/slice_range.py --out data/annot/20261105_103008 --start 0 --count 2165
  python 滑窗标注/slice_range.py --out ... --start 0 --count 2165 --cpu
  python 滑窗标注/slice_range.py --out ... --start 0 --count 20 --no-monitor

特性：
  - 开跑前用 1 秒探针片判定实际解码路径（cuvid / cuda / CPU），日志写明；
  - 每切一片写 <out>/slice_progress.json（原子写），供进度窗口/外部监测；
  - 自动拉起进度窗口（progress_window.py，可用 --no-monitor 关闭）；
  - 失败窗写 <out>/slice_failures.txt，跑完自动重试一次；
  - GPU 切片前锁 SM+显存时钟，结束恢复（需要管理员）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import pandas as pd

import config
import slicer

MONITOR = "progress_window.py"


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _say(msg, fh=None):
    print(msg, flush=True)
    if fh:
        fh.write(msg + "\n")
        fh.flush()


def _write_json(path, data):
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass


def _launch_monitor(out_dir, json_path, log_path):
    """用 pythonw 拉起进度窗口；窗口只读 JSON/日志，关掉不影响切片。"""
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), MONITOR)
    if not os.path.isfile(script):
        return None
    pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    if not os.path.isfile(pyw):
        pyw = sys.executable
    try:
        return subprocess.Popen(
            [pyw, script, "--json", json_path, "--log", log_path],
            cwd=config.WORKSPACE, creationflags=0x00000008)  # DETACHED_PROCESS
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="无 GUI 批量切 2 秒片")
    ap.add_argument("--out", required=True, help="数据集目录（含 windows_index.csv / index_meta.json）")
    ap.add_argument("--start", type=int, default=0, help="起始 win_id")
    ap.add_argument("--count", type=int, default=20, help="数量")
    ap.add_argument("--cpu", action="store_true", help="强制 CPU libx264")
    ap.add_argument("--no-lock", action="store_true", help="不锁 GPU 时钟（调试用）")
    ap.add_argument("--no-monitor", action="store_true", help="不弹进度窗口")
    ap.add_argument("--no-probe", action="store_true", help="跳过解码探针（沿用旧默认 cuvid→cuda）")
    ap.add_argument("--no-retry", action="store_true", help="失败窗不自动重试")
    ap.add_argument("--log", default="", help="同时写日志文件")
    args = ap.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    out_dir = os.path.abspath(args.out)
    ip = os.path.join(out_dir, "windows_index.csv")
    mp = os.path.join(out_dir, "index_meta.json")
    if not os.path.isfile(ip):
        raise SystemExit("缺索引：%s" % ip)
    df = pd.read_csv(ip, encoding="utf-8-sig")
    with open(mp, "r", encoding="utf-8") as f:
        meta = json.load(f)
    vmap = {v["name"]: v for v in meta.get("videos") or []}
    win_sec = float(meta.get("window_sec", config.DEFAULT_WINDOW_SEC))
    sel = df[df["win_id"] >= args.start].head(int(args.count))
    if sel.empty:
        raise SystemExit("没有可选窗口（start=%d）" % args.start)

    prog_path = os.path.join(out_dir, "slice_progress.json")
    fail_path = os.path.join(out_dir, "slice_failures.txt")
    log_path = args.log or ""
    use_lock = bool((not args.cpu) and (not args.no_lock)
                    and getattr(config, "SLICE_GPU_LOCK", True))

    total = len(sel)
    fh = open(log_path, "w", encoding="utf-8") if log_path else None
    prog = {
        "state": "starting", "total": total, "done": 0, "skip": 0, "fail": 0,
        "fail_ids": [], "win_id": None, "avg": 0.0, "elapsed": 0.0, "eta": None,
        "encoder": "", "decoder": "", "strategy": "",
        "gpu": {}, "message": "准备中", "started": _now(), "updated": _now(),
        "out_dir": out_dir,
    }
    _write_json(prog_path, prog)
    if total >= 10 and not args.no_monitor:
        _launch_monitor(out_dir, prog_path, log_path)

    t_all = time.time()
    ok = fail = skip = 0
    dts = []
    fail_ids = []
    last_used = ""
    try:
        _say("数据集：%s" % out_dir, fh)
        _say("窗口：%d 个（win_id %d..%d），窗口 %.1fs"
             % (total, int(sel["win_id"].min()), int(sel["win_id"].max()), win_sec), fh)
        _say("编码器：%s" % slicer.describe_encoder("libx264" if args.cpu else "nvenc"), fh)
        _say("ffmpeg：%s" % (config.get_ffmpeg() or "（未找到）"), fh)
        info = slicer.gpu_info()
        if info:
            _say("GPU：%s" % info, fh)
            if not args.cpu and info.get("sessions", 0) > 0:
                _say("注意：检测到其他 NVENC 会话（远程桌面/录屏）；锁频后通常仍约 1.1 s/片。", fh)

        # ---------------- 时钟锁
        lock = {}
        if use_lock:
            slicer.unlock_gpu_clocks()
            lock = slicer.lock_gpu_clocks(True)
            mx = "%s / %s" % (lock.get("max_sm"), lock.get("max_mem"))
            if lock.get("ok"):
                _say("GPU 时钟已锁定：SM %s MHz / 显存 %s MHz（%s；硬件上限 %s；结束后恢复）"
                     % (lock.get("sm"), lock.get("mem"), lock.get("pstate") or "?", mx), fh)
            else:
                _say("警告：GPU 时钟锁定未生效（%s）" % (lock.get("error") or "未知原因"), fh)
                _say("      请用管理员运行控制台，或手动执行：nvidia-smi -i 0 -lgc %s -lmc %s"
                     % (lock.get("max_sm") or 1785, lock.get("max_mem") or 7001), fh)

        # ---------------- 解码探针
        strategy = "cpu" if args.cpu else None
        enc = "libx264" if args.cpu else "nvenc"
        if not args.cpu and not args.no_probe:
            first = sel.iloc[0]
            src0 = (vmap.get(first["video_name"]) or {}).get("path", "")
            if src0 and os.path.isfile(src0):
                probe_out = os.path.join(out_dir, "video", "_probe.mp4")
                os.makedirs(os.path.dirname(probe_out), exist_ok=True)
                t0 = time.time()
                strategy, results = slicer.probe_strategy(
                    src0, int(first["video_offset_ms"]), probe_out, 1.0,
                    (vmap.get(first["video_name"]) or {}).get("height"))
                _say("解码探针（%.2fs）：" % (time.time() - t0), fh)
                for r in results:
                    _say("  %-6s ok=%s %.2fs decoder=%s%s"
                         % (r["strategy"], r["ok"], r["sec"], r["decoder"] or "-",
                            ("  " + r["error"].replace("\n", " ")[:120]) if r["error"] else ""), fh)
                if strategy == "cpu":
                    enc = "libx264"
                    _say("警告：硬件解码不可用，改用 CPU libx264（约 5 s/片）；"
                         "原因见上面的探针输出。", fh)
                else:
                    _say("选用解码路径：%s" % strategy, fh)
        if strategy is None:
            strategy = "cuvid"

        prog.update({"state": "running", "strategy": strategy,
                     "decoder": strategy if enc == "nvenc" else "software(cpu)",
                     "encoder": "h264_nvenc" if enc == "nvenc" else "libx264",
                     "message": "切片中"})
        _write_json(prog_path, prog)

        last_used = ""
        for _, r in sel.iterrows():
            src = (vmap.get(r["video_name"]) or {}).get("path", "")
            wid = int(r["win_id"])
            out = os.path.join(out_dir, "video", "win_%06d.mp4" % wid)
            if os.path.isfile(out):
                skip += 1
                prog.update({"skip": skip, "win_id": wid, "updated": _now()})
                _write_json(prog_path, prog)
                continue
            if not src or not os.path.isfile(src):
                fail += 1
                fail_ids.append(wid)
                _say("缺源视频：win %d %s" % (wid, r["video_name"]), fh)
                continue
            prog.update({"win_id": wid, "message": "切 win %d" % wid, "updated": _now()})
            _write_json(prog_path, prog)
            try:
                t0 = time.time()
                slicer.slice_one(src, int(r["video_offset_ms"]), win_sec, out,
                                 height=(vmap.get(r["video_name"]) or {}).get("height"),
                                 encoder=enc, strategy=strategy)
                dts.append(time.time() - t0)
                ok += 1
                st = slicer.last_encoder()
                if st.get("encoder") != last_used:
                    _say("实际编码器：%s / 解码：%s（%s）"
                         % (st.get("encoder"), st.get("decoder"),
                            st.get("strategy")), fh)
                    last_used = st.get("encoder")
            except Exception as exc:
                fail += 1
                fail_ids.append(wid)
                _say("失败 win %d：%s" % (wid, exc), fh)
            n = ok + fail
            g = slicer.gpu_clocks() if use_lock else {}
            avg = (sum(dts) / len(dts)) if dts else 0.0
            prog.update({
                "done": ok + skip, "fail": fail, "avg": round(avg, 3),
                "elapsed": round(time.time() - t_all, 1),
                "eta": round((total - ok - skip - fail) * avg, 0) if avg else None,
                "gpu": {k: g.get(k) for k in ("sm", "mem", "video", "pstate")} if g else {},
                "updated": _now(), "message": "切片中",
            })
            _write_json(prog_path, prog)
            if n and n % 10 == 0:
                print_extra = ("；GPU %s / %s MHz %s" % (g.get("sm"), g.get("mem"), g.get("pstate"))
                               if g else "")
                _say("已切 %d / %d，平均 %.2f s/片%s"
                     % (ok + skip + fail, total, avg, print_extra), fh)
            if ok == 1 and dts and dts[0] > 3.0:
                g2 = slicer.gpu_clocks()
                _say("提示：首片 %.2f s，偏慢；解码=%s GPU %s/%s %s。"
                     "若持续偏慢，检查探针结论和 GPU 占用。"
                     % (dts[0], slicer.last_encoder().get("decoder"),
                        g2.get("sm"), g2.get("mem"), g2.get("pstate")), fh)

        # ---------------- 失败重试
        if fail_ids and not args.no_retry:
            _say("重试失败窗：%d 个" % len(fail_ids), fh)
            retry_ids = list(fail_ids)
            fail_ids = []
            fail = 0
            for wid in retry_ids:
                row = sel[sel["win_id"] == wid]
                if row.empty:
                    continue
                r = row.iloc[0]
                src = (vmap.get(r["video_name"]) or {}).get("path", "")
                out = os.path.join(out_dir, "video", "win_%06d.mp4" % wid)
                try:
                    slicer.slice_one(src, int(r["video_offset_ms"]), win_sec, out,
                                     height=(vmap.get(r["video_name"]) or {}).get("height"),
                                     encoder=enc, strategy=strategy)
                    ok += 1
                    _say("重试成功 win %d" % wid, fh)
                except Exception as exc:
                    fail += 1
                    fail_ids.append(wid)
                    _say("重试仍失败 win %d：%s" % (wid, exc), fh)
            try:
                with open(fail_path, "w", encoding="utf-8") as ff:
                    for wid in fail_ids:
                        ff.write("%d\n" % wid)
            except OSError:
                pass

        dt = time.time() - t_all
        avg = (sum(dts) / len(dts)) if dts else 0.0
        _say("完成：新切 %d / 跳过 %d / 失败 %d；总 %.1f s，平均 %.2f s/片（解码 %s）"
             % (ok, skip, fail, dt, avg, strategy), fh)
        prog.update({"state": "done" if fail == 0 else "error",
                     "done": ok + skip, "fail": fail, "fail_ids": fail_ids,
                     "avg": round(avg, 3), "elapsed": round(dt, 1), "eta": 0,
                     "message": "完成" if fail == 0 else "完成（有失败）",
                     "updated": _now()})
        _write_json(prog_path, prog)
        return 0 if fail == 0 else 1
    except KeyboardInterrupt:
        prog.update({"state": "error", "message": "被中断", "updated": _now()})
        _write_json(prog_path, prog)
        raise
    finally:
        if use_lock:
            u = slicer.unlock_gpu_clocks()
            if not u.get("ok"):
                _say("警告：GPU 锁频未恢复，可手动执行 nvidia-smi -i 0 -rgc -rmc", fh)
        if fh:
            fh.close()


if __name__ == "__main__":
    sys.exit(main())
