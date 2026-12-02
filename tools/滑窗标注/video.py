# -*- coding: utf-8 -*-
"""视频文件夹扫描：文件名 14 位时间 → 起点，ffprobe → 时长/创建时间。"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timedelta, timezone

import config
import timelib


class VideoError(Exception):
    pass


def _run(cmd, timeout=120):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def probe(path, ffprobe=None):
    """读时长/宽高/creation_time；失败字段为空。"""
    res = {"duration_ms": None, "width": None, "height": None,
           "creation_ms": None, "error": ""}
    fp = ffprobe or config.get_ffprobe()
    if fp:
        try:
            r = _run([fp, "-v", "error", "-show_streams", "-show_format",
                      "-of", "json", path])
            doc = json.loads(r.stdout or "{}")
            fmt = doc.get("format") or {}
            dur = fmt.get("duration")
            if dur not in (None, ""):
                res["duration_ms"] = int(round(float(dur) * 1000))
            ct = (fmt.get("tags") or {}).get("creation_time")
            if ct:
                dt = timelib.try_parse_datetime(ct)
                if dt is not None:
                    res["creation_ms"] = int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)
            for s in doc.get("streams") or []:
                if s.get("codec_type") == "video":
                    res["width"] = s.get("width")
                    res["height"] = s.get("height")
                    break
        except Exception as exc:
            res["error"] = "%s: %s" % (type(exc).__name__, exc)
    if res["duration_ms"] is None:
        # 兜底：ffmpeg -i 的 Duration 行
        ff = config.get_ffmpeg()
        if ff:
            try:
                r = _run([ff, "-hide_banner", "-i", path])
                text = (r.stderr or "") + (r.stdout or "")
                import re
                m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
                if m:
                    sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
                    res["duration_ms"] = int(round(sec * 1000))
            except Exception as exc:
                res["error"] = res["error"] or str(exc)
    return res


def load_overrides(path):
    """video_starts.csv：video,start,offset_sec（start 为 CST 时间文本，可空）。"""
    out = {}
    if not path or not os.path.isfile(path):
        return out
    import csv
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("video") or row.get("name") or "").strip()
            if not name:
                continue
            out[name] = {
                "start": (row.get("start") or "").strip(),
                "offset_sec": float(row.get("offset_sec") or 0.0),
            }
    return out


def discover(video_dir, overrides=None, ffprobe=None, progress=None):
    """返回按起点排序的视频列表；识别不出时间的进 errors。"""
    if not video_dir or not os.path.isdir(video_dir):
        raise VideoError("视频文件夹不存在：%s" % video_dir)
    overrides = overrides or {}
    items = []
    errors = []
    for name in sorted(os.listdir(video_dir)):
        if not name.lower().endswith(config.VIDEO_EXTS):
            continue
        path = os.path.join(video_dir, name)
        if not os.path.isfile(path):
            continue
        meta = probe(path, ffprobe=ffprobe)
        start_fn = timelib.parse_video_start(name)
        start_fn_ms = timelib.cst_naive_to_epoch_ms(start_fn) if start_fn else None
        ov = overrides.get(name) or {}
        start_ms = None
        if ov.get("start"):
            dt = timelib.try_parse_datetime(ov["start"])
            if dt is not None:
                start_ms = timelib.cst_naive_to_epoch_ms(dt)
        if start_ms is None and start_fn_ms is not None:
            start_ms = start_fn_ms + int(round(float(ov.get("offset_sec") or 0.0) * 1000))
        if start_ms is None:
            start_ms = meta.get("creation_ms")
        warnings = []
        if start_fn_ms is not None and meta.get("creation_ms") is not None:
            diff = abs(start_fn_ms - meta["creation_ms"]) / 1000.0
            if diff > 0.5:
                warnings.append("文件名与 creation_time 差 %.1f s" % diff)
        item = {
            "name": name,
            "path": os.path.abspath(path),
            "start_ms": start_ms,
            "end_ms": (start_ms + meta["duration_ms"]) if (start_ms is not None and meta.get("duration_ms")) else None,
            "duration_ms": meta.get("duration_ms"),
            "start_filename_ms": start_fn_ms,
            "start_metadata_ms": meta.get("creation_ms"),
            "width": meta.get("width"),
            "height": meta.get("height"),
            "warnings": warnings,
            "error": "",
        }
        if start_ms is None:
            item["error"] = "没有可用起点（文件名无 14 位时间、也没有 creation_time）"
        elif not meta.get("duration_ms"):
            item["error"] = "读不到视频时长"
        if item["error"]:
            errors.append(item)
        items.append(item)
        if progress:
            progress("%s  %s  %s" % (name, timelib.ms_to_hms(start_ms) if start_ms else "?",
                                     "OK" if not item["error"] else item["error"]))
    items.sort(key=lambda x: (x["start_ms"] if x["start_ms"] is not None else 0, x["name"]))
    return items, errors
