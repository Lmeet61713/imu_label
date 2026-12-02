# -*- coding: utf-8 -*-
"""2 秒小视频切片（ffmpeg），懒切/按范围切。

编码策略：
  1. 默认 GPU：CUDA 硬解（4K HEVC 10-bit）→ scale_cuda（同时转 yuv420p）→ h264_nvenc；
  2. NVENC/CUDA 不可用或命令失败：自动回退 CPU libx264；
  3. 源视频只读，输出只写到 out。
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import time

import config

_CAPS = {}
LAST = {"encoder": "", "decoder": "", "strategy": "", "ffmpeg_sec": 0.0,
        "probe_sec": 0.0, "error": ""}


class SliceError(Exception):
    pass


def last_encoder():
    """最近一次 slice_one 实际用的编码器 + 回退原因。"""
    return dict(LAST)


def _run(cmd, timeout=600):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _caps(ff):
    """探测 ffmpeg 是否支持 cuda 硬解 / scale_cuda / h264_nvenc（缓存）。"""
    key = os.path.abspath(ff)
    if key in _CAPS:
        return _CAPS[key]
    caps = {"nvenc": False, "cuda": False, "scale_cuda": False}
    try:
        out = _run([ff, "-hide_banner", "-encoders"], timeout=30).stdout or ""
        caps["nvenc"] = "h264_nvenc" in out
        out = _run([ff, "-hide_banner", "-hwaccels"], timeout=30).stdout or ""
        caps["cuda"] = "cuda" in out
        out = _run([ff, "-hide_banner", "-filters"], timeout=30).stdout or ""
        caps["scale_cuda"] = "scale_cuda" in out
    except Exception:
        pass
    _CAPS[key] = caps
    return caps


def encoder_name(prefer=None, ffmpeg=None):
    """返回实际会用的编码器：h264_nvenc 或 libx264。"""
    ff = ffmpeg or config.get_ffmpeg()
    prefer = (prefer or config.SLICE_ENCODER or "auto").lower()
    if prefer == "libx264":
        return "libx264"
    if config.SLICE_GPU and ff:
        c = _caps(ff)
        if c["nvenc"] and c["cuda"] and c["scale_cuda"]:
            return "h264_nvenc"
    return "libx264"


def describe_encoder(prefer=None):
    enc = encoder_name(prefer)
    if enc == "h264_nvenc":
        return "h264_nvenc（CUDA 硬解 + NVENC）"
    return "libx264（CPU）"


def gpu_info():
    """查 NVENC 会话数/编码器占用；有其他会话说明远程桌面/录屏在抢编码器。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        r = subprocess.run([exe, "--query-gpu=encoder.stats.sessionCount,utilization.encoder",
                            "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=15)
        line = (r.stdout or "").strip().splitlines()[0]
        parts = [x.strip() for x in line.split(",")]
        return {"sessions": int(parts[0]), "encoder_pct": parts[1].replace("%", "").strip()}
    except Exception:
        return {}


_SMI = {"path": None}


def _smi_exe():
    if _SMI["path"] is None:
        _SMI["path"] = shutil.which("nvidia-smi") or ""
    return _SMI["path"] or None


def _smi(args, timeout=25):
    exe = _smi_exe()
    if not exe:
        return None
    try:
        return subprocess.run([exe] + [str(a) for a in args],
                              capture_output=True, text=True, timeout=timeout)
    except Exception:
        return None


def _smi_clock(text):
    """解析 `1785 MHz` / `N/A` 之类的字段，返回 int 或 None。"""
    m = re.search(r"\d+", text or "")
    return int(m.group(0)) if m else None


def gpu_clocks():
    """当前 SM/显存/视频引擎时钟与 P-state；失败返回 {}。"""
    r = _smi(["--query-gpu=clocks.current.graphics,clocks.current.memory,"
              "clocks.current.video,pstate", "--format=csv,noheader"], 12)
    if not r or r.returncode != 0 or not (r.stdout or "").strip():
        return {}
    parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < 3:
        return {}
    return {"sm": _smi_clock(parts[0]), "mem": _smi_clock(parts[1]),
            "video": _smi_clock(parts[2]),
            "pstate": parts[3] if len(parts) > 3 else ""}


def gpu_max_clocks():
    """硬件最高 SM/显存时钟；失败返回 {}。"""
    r = _smi(["--query-gpu=clocks.max.graphics,clocks.max.memory",
              "--format=csv,noheader"], 12)
    if not r or r.returncode != 0 or not (r.stdout or "").strip():
        return {}
    parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < 2:
        return {}
    return {"sm": _smi_clock(parts[0]), "mem": _smi_clock(parts[1])}


def unlock_gpu_clocks():
    """解除 SM/显存锁频（-rgc / -rmc）。返回 {ok, sm, mem, pstate}。"""
    res = {"ok": False, "sm": None, "mem": None, "pstate": "", "error": ""}
    if not _smi_exe():
        res["error"] = "找不到 nvidia-smi"
        return res
    r1 = _smi(["-i", "0", "-rgc"])
    r2 = _smi(["-i", "0", "-rmc"])
    res["ok"] = bool(r1 and r1.returncode == 0)
    if r1 is not None and r1.returncode != 0:
        res["error"] = ((r1.stderr or r1.stdout or "").strip())[-200:]
    res.update({k: v for k, v in gpu_clocks().items() if k in ("sm", "mem", "pstate")})
    return res


def lock_gpu_clocks(enable=True, pin_max=None, verify=True):
    """切片期间把 GPU 锁到最高频（SM + 显存），结束后恢复。

    只锁 SM（旧的 `-lgc 1000,1785`）不够：GPU 空闲在 P8 时，`-lgc` 只会把 SM 抬到
    ~1005MHz、显存仍停在 810MHz（P5），NVENC/NVDEC 依然被显存带宽拖慢（实测 3.9–8.8 s/片）。
    必须同时 `-lmc` 锁显存，GPU 才会进 P0（1785/7001），回到 ~1.1 s/片。

    返回 {"ok", "sm_locked", "mem_locked", "sm", "mem", "pstate",
          "max_sm", "max_mem", "error"}；`ok` 表示锁频已执行且读回时钟达标。
    """
    if not enable:
        return unlock_gpu_clocks()

    res = {"ok": False, "sm_locked": False, "mem_locked": False,
           "sm": None, "mem": None, "pstate": "",
           "max_sm": None, "max_mem": None, "error": ""}
    if not _smi_exe():
        res["error"] = "找不到 nvidia-smi（跳过锁频）"
        return res

    mx = gpu_max_clocks()
    sm_max, mem_max = mx.get("sm"), mx.get("mem")
    res["max_sm"], res["max_mem"] = sm_max, mem_max
    if not sm_max:
        sm_max = 1785
    if pin_max is None:
        pin_max = bool(getattr(config, "SLICE_GPU_LOCK_MAX", True))

    sm_arg = ("%d,%d" % (sm_max, sm_max)) if pin_max else ("1000,%d" % sm_max)
    r = _smi(["-i", "0", "-lgc", sm_arg])
    res["sm_locked"] = bool(r and r.returncode == 0)
    if not res["sm_locked"] and pin_max:
        # 某些卡不允许 min=max，退一步锁 1000~max
        r = _smi(["-i", "0", "-lgc", "1000,%d" % sm_max])
        res["sm_locked"] = bool(r and r.returncode == 0)
    if not res["sm_locked"]:
        res["error"] = ((r.stderr or r.stdout or "").strip()[-300:]
                        if r is not None else "nvidia-smi 调用失败")
    if mem_max:
        r2 = _smi(["-i", "0", "-lmc", str(mem_max)])
        res["mem_locked"] = bool(r2 and r2.returncode == 0)
        if not res["mem_locked"] and not res["error"]:
            res["error"] = ((r2.stderr or r2.stdout or "").strip()[-300:]
                            if r2 is not None else "nvidia-smi 调用失败")

    # 读回实际时钟：低功耗状态下驱动可能要 1–2 秒才切换
    # 锁频命令本身就失败时（常见于非管理员）不再空等
    deadline = time.time() + (3.0 if (res["sm_locked"] or res["mem_locked"]) else 0)
    c = {}
    while time.time() < deadline:
        c = gpu_clocks()
        sm_ok = sm_max and c.get("sm") and c["sm"] >= 0.85 * sm_max
        mem_ok = (not mem_max) or (c.get("mem") and c["mem"] >= 0.85 * mem_max)
        if sm_ok and mem_ok:
            break
        time.sleep(0.4)
    res.update({k: c.get(k) for k in ("sm", "mem", "pstate")})

    if verify:
        sm_ok = bool(sm_max and res["sm"] and res["sm"] >= 0.85 * sm_max)
        mem_ok = (not mem_max) or bool(res["mem"] and res["mem"] >= 0.85 * mem_max)
        res["ok"] = bool(res["sm_locked"] and sm_ok and mem_ok)
        if not res["ok"] and not res["error"]:
            res["error"] = "锁频已执行但读回偏低（SM %s / 显存 %s MHz）" % (
                res["sm"], res["mem"])
    else:
        res["ok"] = bool(res["sm_locked"])
    return res


def probe_duration_ms(path, ffprobe=None):
    fp = ffprobe or config.get_ffprobe()
    if not fp or not os.path.isfile(path):
        return None
    try:
        r = subprocess.run([fp, "-v", "error", "-show_entries", "format=duration",
                            "-of", "default=nw=1:nk=1", path],
                           capture_output=True, text=True, timeout=60)
        s = (r.stdout or "").strip()
        return int(round(float(s) * 1000)) if s else None
    except Exception:
        return None


def clip_path(out_dir, win_id):
    return os.path.join(os.path.abspath(out_dir), "video", "win_%06d.mp4" % int(win_id))


def _height_arg(height, max_height):
    max_h = int(max_height if max_height is not None else config.SLICE_MAX_HEIGHT)
    if not max_h:
        return "ih"
    # height 未知时也缩到 1080，避免 4K 编码把时间拖到 7 秒
    if height and int(height) <= max_h:
        return "ih"
    return str(max_h)


def _gpu_cmd(ff, src, offset_ms, dur_sec, out, height, max_height, cq,
             strategy="cuda", verbose=False):
    """策略：
      cuvid = 显式 hevc_cuvid 解码（NVDEC；失败会硬报错，不会静默软解）
      cuda  = -hwaccel cuda（原生 hevc + CUDA 帧；失败时 ffmpeg 可能悄悄退软解）
    """
    h = _height_arg(height, max_height)
    vf = "scale_cuda=-2:%s:format=yuv420p" % h
    cmd = [ff, "-hide_banner", "-loglevel", "verbose" if verbose else "warning",
           "-nostdin",
           "-ss", "%.3f" % (max(0, int(offset_ms)) / 1000.0),
           "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    if strategy == "cuvid":
        cmd += ["-c:v", "hevc_cuvid"]
    cmd += ["-i", src,
            "-t", "%.3f" % float(dur_sec),
            "-an", "-vf", vf,
            "-c:v", "h264_nvenc", "-preset", config.SLICE_NVENC_PRESET,
            "-rc", "vbr", "-cq", str(int(cq or config.SLICE_CQ)), "-b:v", "0",
            "-movflags", "+faststart", "-y", out]
    return cmd


def detect_decoder(stderr):
    """从 ffmpeg stderr 判断解码路径：cuvid / cuda / software(fallback) / ''。"""
    s = (stderr or "").lower()
    if ("failed setup for format cuda" in s
            or "hwaccel initialisation returned error" in s
            or "no device available" in s):
        return "software(fallback)"
    if "hevc_cuvid" in s and "original: cuda" in s:
        return "cuvid"
    if "pixfmt:cuda" in s or "original: cuda" in s:
        return "cuda"
    if "hevc_cuvid" in s:
        return "cuvid"
    return ""


def _cpu_cmd(ff, src, offset_ms, dur_sec, out, height, max_height, crf):
    max_h = int(max_height if max_height is not None else config.SLICE_MAX_HEIGHT)
    vf = []
    # height 未知也缩到 1080，避免 4K CPU 编码
    if max_h and (not height or int(height) > max_h):
        vf.append("scale=-2:%d" % max_h)
    vf.append("format=yuv420p")
    return [ff, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-ss", "%.3f" % (max(0, int(offset_ms)) / 1000.0),
            "-i", src,
            "-t", "%.3f" % float(dur_sec),
            "-an", "-vf", ",".join(vf),
            "-c:v", "libx264", "-crf", str(int(crf or config.SLICE_CRF)),
            "-preset", config.SLICE_PRESET, "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-y", out]


def _clean(path):
    try:
        if os.path.isfile(path) and os.path.getsize(path) == 0:
            os.remove(path)
    except OSError:
        pass


def _check(out, dur_sec):
    if not os.path.isfile(out) or os.path.getsize(out) <= 0:
        raise SliceError("没有生成输出：%s" % out)
    dur = probe_duration_ms(out)
    if dur is not None and dur < int(dur_sec * 1000) * 0.5:
        raise SliceError("切片时长异常：%s（%d ms）" % (out, dur))
    return out


def slice_one(src, offset_ms, dur_sec, out, height=None, max_height=None, crf=None,
              ffmpeg=None, encoder=None, strategy=None):
    """从 src 的 offset_ms 起切 dur_sec 秒到 out。

    strategy: None=先 cuvid 再 cuda；"cuvid"/"cuda"=只用该硬解；"cpu"=CPU libx264。
    每片记录 LAST：encoder / decoder / strategy / ffmpeg_sec / probe_sec。
    """
    ff = ffmpeg or config.get_ffmpeg()
    if not ff:
        raise SliceError("找不到 ffmpeg（设 ANNOTATE_FFMPEG 或装 imageio-ffmpeg）")
    if not os.path.isfile(src):
        raise SliceError("源视频不存在：%s" % src)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    def _finish(enc, decoder, st, t_ff, t_probe):
        LAST.update(encoder=enc, decoder=decoder, strategy=st,
                    ffmpeg_sec=round(t_ff, 3), probe_sec=round(t_probe, 3), error="")
        return out

    enc = encoder_name(encoder, ff)
    if enc == "h264_nvenc" and strategy != "cpu":
        if strategy in ("cuvid", "cuda"):
            tries = [strategy]
        else:
            tries = ["cuvid", "cuda"]
        last_err = ""
        for st in tries:
            try:
                t0 = time.time()
                r = _run(_gpu_cmd(ff, src, offset_ms, dur_sec, out, height, max_height,
                                  crf, strategy=st, verbose=(strategy is not None)))
                t_ff = time.time() - t0
                if r.returncode != 0:
                    raise SliceError((r.stderr or "")[-600:])
                dec = detect_decoder(r.stderr) or st
                if dec == "software(fallback)":
                    # 显式 cuvid 不该出现；cuda 路径出现说明硬解没起来
                    raise SliceError("硬件解码未生效（%s）：%s"
                                     % (dec, (r.stderr or "")[-600:]))
                t1 = time.time()
                _check(out, dur_sec)
                t_probe = time.time() - t1
                return _finish("h264_nvenc", dec, st, t_ff, t_probe)
            except Exception as exc:
                _clean(out)
                last_err = str(exc)[-600:]
        # 硬解都不行 → CPU libx264，并把原因留给调用方
        LAST["error"] = last_err
    elif enc == "h264_nvenc" and strategy == "cpu":
        LAST["error"] = "按调用方要求走 CPU"

    t0 = time.time()
    r = _run(_cpu_cmd(ff, src, offset_ms, dur_sec, out, height, max_height, crf))
    t_ff = time.time() - t0
    if r.returncode != 0:
        LAST.update(encoder="libx264", decoder="", strategy="cpu",
                    ffmpeg_sec=round(t_ff, 3), probe_sec=0.0,
                    error=(r.stderr or "")[-500:])
        raise SliceError("ffmpeg 切片失败：%s\n%s"
                         % (os.path.basename(out), (r.stderr or "")[-800:]))
    t1 = time.time()
    _check(out, dur_sec)
    return _finish("libx264", "software(cpu)", "cpu", t_ff, time.time() - t1)


def probe_strategy(src, offset_ms, out, dur_sec=1.0, height=None, ffmpeg=None):
    """用 1 秒探针片判定实际解码路径。

    依次试 cuvid / cuda；谁成功且不慢就用谁。返回 (strategy, results)；
    strategy="cpu" 表示硬解不可用，调用方应改用 libx264。
    """
    ff = ffmpeg or config.get_ffmpeg()
    if not ff:
        return "cpu", [{"strategy": "none", "ok": False, "sec": 0.0,
                        "decoder": "", "error": "找不到 ffmpeg"}]
    results = []
    ok_list = []
    for st in ("cuvid", "cuda"):
        t0 = time.time()
        try:
            r = _run(_gpu_cmd(ff, src, offset_ms, dur_sec, out, height, None, None,
                              strategy=st, verbose=True))
            dt = time.time() - t0
            dec = detect_decoder(r.stderr)
            ok = (r.returncode == 0 and dec not in ("", "software(fallback)"))
            results.append({"strategy": st, "ok": ok, "sec": round(dt, 3),
                            "decoder": dec,
                            "error": "" if ok else (r.stderr or "")[-400:]})
            if ok:
                ok_list.append((dt, st))
        except Exception as exc:
            results.append({"strategy": st, "ok": False, "sec": round(time.time() - t0, 3),
                            "decoder": "", "error": str(exc)[-300:]})
        finally:
            try:
                if os.path.isfile(out) and os.path.getsize(out) > 0:
                    os.remove(out)
            except OSError:
                pass
    if not ok_list:
        return "cpu", results
    # 成功里选更快的；若都 >2.5s 仍然选快的那个（可能是别的瓶颈）
    return min(ok_list)[1], results

# ---------------------------------------------------------------- 合并切片（segment muxer）
# 参考原视频切片实现（segment muxer 方案）：
#   连续秒合成一段 → 一段只启动一个 ffmpeg（segment muxer 每秒出 1 个 1 秒片）
#   → 每个 2 秒窗用两个相邻 1 秒片 -c copy 拼接。
# 这样避免每片启动一次 ffmpeg，也把 4K 解码/编码集中成连续流。
MERGE_HOLE_SEC = 2.0
MAX_RUN_SEC = 400


def _safe_name(name):
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(name))


def _seg_cmd(ff, src, t0, span, seg_pat, height, encoder):
    max_h = int(config.SLICE_MAX_HEIGHT)
    h = "ih" if (height and int(height) <= max_h) else str(max_h)
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if encoder == "h264_nvenc":
        cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    cmd += ["-ss", "%.3f" % float(t0), "-i", src, "-t", "%.3f" % float(span), "-an"]
    if encoder == "h264_nvenc":
        cmd += ["-vf", "scale_cuda=-2:%s:format=nv12" % h,
                "-c:v", "h264_nvenc", "-preset", config.SLICE_NVENC_PRESET,
                "-cq", str(int(config.SLICE_CQ)), "-g", "60"]
    else:
        vf = []
        if h != "ih":
            vf.append("scale=-2:%s" % h)
        vf.append("format=yuv420p")
        cmd += ["-vf", ",".join(vf), "-c:v", "libx264",
                "-crf", str(int(config.SLICE_CRF)), "-preset", config.SLICE_PRESET,
                "-g", "60", "-force_key_frames", "expr:gte(t,n_forced*1)"]
    cmd += ["-f", "segment", "-segment_time", "1", "-reset_timestamps", "1",
            "-segment_format", "mp4", seg_pat]
    return cmd


def _concat2(ff, a, b, out):
    lst = out + ".concat.txt"
    with open(lst, "w", encoding="utf-8") as f:
        for p in (a, b):
            f.write("file '%s'\n" % os.path.abspath(p).replace("\\", "/"))
    try:
        r = _run([ff, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                  "-f", "concat", "-safe", "0", "-i", lst,
                  "-c", "copy", "-movflags", "+faststart", out])
    finally:
        try:
            os.remove(lst)
        except OSError:
            pass
    if r.returncode != 0:
        raise SliceError((r.stderr or "")[-600:])


def slice_batch(rows, meta, out_dir, encoder="nvenc", progress=None):
    """合并切片：按视频把连续秒并成一段，段内 segment muxer 出 1 秒片，再两两拼 2 秒窗。

    rows: 可迭代的索引行（win_id/video_name/video_offset_ms）。
    返回 {ok, skip, fail, avg, elapsed}；avg 为总耗时/新切片数。
    """
    ff = config.get_ffmpeg()
    if not ff:
        raise SliceError("找不到 ffmpeg")
    vmap = {v["name"]: v for v in meta.get("videos") or []}
    win_sec = float(meta.get("window_sec", config.DEFAULT_WINDOW_SEC))
    if abs(win_sec - 2.0) > 0.01:
        raise SliceError("合并切片只支持 2 秒窗（当前 %.3f）" % win_sec)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(os.path.join(out_dir, "video"), exist_ok=True)
    if hasattr(rows, "iterrows"):
        rows = [r for _, r in rows.iterrows()]
    else:
        rows = list(rows)
    groups = {}
    for r in rows:
        groups.setdefault(r["video_name"], []).append(r)

    ok = fail = skip = 0
    t_all = time.time()
    last_log = -1

    def log(msg):
        nonlocal last_log
        if progress and (ok + fail) != last_log and (ok + fail) % 10 == 0:
            last_log = ok + fail
            progress(msg)

    def do_one(r, out):
        nonlocal ok, fail
        try:
            src = (vmap.get(r["video_name"]) or {}).get("path", "")
            height = (vmap.get(r["video_name"]) or {}).get("height")
            slice_one(src, int(r["video_offset_ms"]), win_sec, out,
                      height=height, encoder=encoder)
            ok += 1
        except Exception as exc:
            fail += 1
            if progress:
                progress("失败 win %d：%s" % (int(r["win_id"]), exc))

    for vname, rs in groups.items():
        v = vmap.get(vname) or {}
        src = v.get("path", "")
        if not src or not os.path.isfile(src):
            fail += len(rs)
            if progress:
                progress("缺源视频：%s（%d 窗）" % (vname, len(rs)))
            continue
        todo, fallback = [], []
        for r in rs:
            out = os.path.join(out_dir, "video", "win_%06d.mp4" % int(r["win_id"]))
            if os.path.isfile(out):
                skip += 1
                continue
            off = int(r["video_offset_ms"])
            sec = int(round(off / 1000.0))
            if abs(off - sec * 1000) > 40:
                fallback.append((r, out))       # 非整秒窗，回退逐片
            else:
                todo.append((r, sec, out))
        for r, out in fallback:
            do_one(r, out)
        if not todo:
            continue
        secs = sorted(set(s for _, s, _ in todo) | set(s + 1 for _, s, _ in todo))
        runs, cur = [], []
        for s in secs:
            if cur and (s - cur[-1] > MERGE_HOLE_SEC or s - cur[0] >= MAX_RUN_SEC):
                runs.append(cur)
                cur = []
            cur.append(s)
        if cur:
            runs.append(cur)

        seg_root = os.path.join(out_dir, "_seg_tmp", _safe_name(vname))
        for run in runs:
            t0, t1 = run[0], run[-1]
            span = t1 - t0 + 1
            items = [(r, s, o) for r, s, o in todo if t0 <= s <= t1]
            if not items:
                continue
            shutil.rmtree(seg_root, ignore_errors=True)
            os.makedirs(seg_root, exist_ok=True)
            pat = os.path.join(seg_root, "seg_%05d.mp4")
            try:
                res = _run(_seg_cmd(ff, src, t0, span, pat, v.get("height"), encoder),
                           timeout=7200)
                if res.returncode != 0:
                    raise SliceError((res.stderr or "")[-600:])
                segs = sorted(glob.glob(os.path.join(seg_root, "seg_*.mp4")))
                if len(segs) < span:
                    raise SliceError("段数不足：%d < %d" % (len(segs), span))
            except Exception as exc:
                if progress:
                    progress("合并段失败，回退逐片：%s" % str(exc)[:200])
                for r, s, o in items:
                    do_one(r, o)
                shutil.rmtree(seg_root, ignore_errors=True)
                continue

            for r, s, o in items:
                a = segs[s - t0]
                b = segs[s - t0 + 1] if s + 1 <= t1 else None
                if b is None:
                    do_one(r, o)
                    continue
                try:
                    _concat2(ff, a, b, o)
                    _check(o, win_sec)
                    ok += 1
                    if progress and (ok + fail) % 10 == 0:
                        progress("已切 %d / %d" % (ok + fail, len(rows)))
                except Exception as exc:
                    fail += 1
                    if progress:
                        progress("拼接失败 win %d：%s" % (int(r["win_id"]), str(exc)[:200]))
            shutil.rmtree(seg_root, ignore_errors=True)

    elapsed = time.time() - t_all
    avg = elapsed / ok if ok else 0.0
    return {"ok": ok, "skip": skip, "fail": fail, "avg": avg, "elapsed": elapsed}

