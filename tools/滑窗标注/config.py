# -*- coding: utf-8 -*-
"""滑窗标注 v4 配置：通用滑窗索引标注（2 秒窗、1 秒步长）。

设计口径见 README.md：
  - 用户指定一个九轴数据文件 + 一个视频文件夹；
  - 窗口 N 秒（默认 2）、步长 M 秒（默认 1），起点对齐整秒；
  - 标签只写索引表，不写回大表、不导出每窗小表、不生成 npy；
  - 120 槽 mask 由模型侧处理，本工具只检测/报告缺失。
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
TOOLS_DIR = os.path.dirname(APP_ROOT)

# 项目根：从工具目录逐级向上找带 data/ 的目录，兼容 tools/<工具>/ 布局
WORKSPACE = TOOLS_DIR
while os.path.dirname(WORKSPACE) != WORKSPACE and not os.path.isdir(
        os.path.join(WORKSPACE, "data")):
    WORKSPACE = os.path.dirname(WORKSPACE)

DATA_DIR = os.path.join(WORKSPACE, "data")
ANNOT_ROOT = os.path.join(DATA_DIR, "annot")
SETTINGS_FILE = os.path.join(APP_ROOT, "_settings.json")
CODE_DIR = os.path.join(WORKSPACE, "code")          # night_imu 包所在目录
POSTTRAIN_DIR = os.path.join(WORKSPACE, "posttrain")
ARTIFACTS_DIR = os.path.join(WORKSPACE, "artifacts")

# 批量切片：GUI 调 tools/批量切片_gui.bat，切片脚本在本目录
SLICE_BAT = os.path.join(TOOLS_DIR, "批量切片_gui.bat")
SLICE_SCRIPT = os.path.join(APP_ROOT, "slice_range.py")

ROWS_PER_SEC = 60
DEFAULT_WINDOW_SEC = 2
DEFAULT_STRIDE_SEC = 1
MIN_WINDOW_SEC = 2
MAX_WINDOW_SEC = 60
MIN_STRIDE_SEC = 1
MIN_SAMPLES_PER_WINDOW = 100   # 采样点少于该值的窗直接剔除

# v5：取消静态/动态/定制分层，只剩一层“动作”；“坐”已移除
LABEL_GROUPS = {
    "static": ["站", "侧躺", "走", "跑", "跳", "嗅/进食", "后退站立", "趴着", "摇头晃脑"],
}
LAYER_LABELS = {"static": "动作"}
LAYER_COLUMNS = {"static": "static_label"}
LAYER_ORDER = ("static",)
# 扁平列表：1–9 对应下面 9 个动作
LABELS = [x for layer in LAYER_ORDER for x in LABEL_GROUPS[layer]]

# 软标签：选中标签 0.9，同层其余标签均分剩下的 0.1
SOFT_MAX = 0.9
# 快捷键：1–9 标动作，0 清空当前目标（整窗或当前侧）
LABEL_KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".m4v", ".ts")

# 切片
SLICE_MAX_HEIGHT = 1080
SLICE_CRF = 23
SLICE_PRESET = "veryfast"
# GPU：优先 CUDA 硬解 + scale_cuda + h264_nvenc；失败自动回退 CPU libx264
SLICE_GPU = True
SLICE_ENCODER = "auto"          # auto | nvenc | libx264
SLICE_NVENC_PRESET = "p4"
SLICE_CQ = 23
# 切片期间把 GPU 锁到最高频（SM + 显存，需管理员）：空闲 P8 时只锁 SM 仍会掉到 P5，
# NVENC/NVDEC 被显存带宽拖慢到 4–9 s/片；SM+显存都锁才会回 P0，约 1.1 s/片。
SLICE_GPU_LOCK = True
SLICE_GPU_LOCK_MAX = True       # True=锁到硬件最高频（最快）；False=只保证 ≥1000MHz

DEFAULT_SETTINGS = {
    "data_file": "",
    "video_dir": "",
    "out_dir": "",
    "window_sec": DEFAULT_WINDOW_SEC,
    "stride_sec": DEFAULT_STRIDE_SEC,
    "gpu": True,
    "last_out": "",
    # ---- ④ 模型推理页 ----
    "last_txt": "",             # 上次选的 labels_txt
    "infer_python": "",         # 推理解释器（空=自动探测 DL2027）
    "infer_device": "cpu",      # cpu / cuda
    "last_model_id": "",        # 上次选的 checkpoint id
    "infer_mode": "single",     # single / batch（④ 页单独 vs 批量推理）
    "last_batch_dir": "",       # 上次批量推理的 txt 文件夹
    # ---- ⑤ 训练日志页 ----
    "history_style": "card",    # card / timeline / compact
    "history_show_smoke": False,
    "history_filter_mode": "all",
    "history_filter_arch": "all",
    # ---- ① 页「连续切」开关（2 s 不重叠 + 全量无标签 txt；可标注）----
    "test_data": "",            # 兼容键（旧 ⑥ 页遗留，当前无 UI 使用）
    "test_videos": "",          # 兼容键
    "test_out": "",             # 兼容键
    "test_mode": False,         # ① 页「连续切」开关：步长=窗口（不重叠），不禁用标注
}

# ---- 推理子进程（GUI 进程无 torch，必须交给训练环境执行） ----
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
INFER_MODULE = "night_imu.downstream"
KNOWN_INFER_PYTHONS = ()  # 可移植版：用 NIGHT_IMU_PY 环境变量或当前解释器


def ensure_code_on_path():
    """把项目 code/ 放进 sys.path，供 GUI 进程 import registry（registry 不含 torch）。"""
    if CODE_DIR not in sys.path:
        sys.path.insert(0, CODE_DIR)
    return CODE_DIR


def infer_python_candidates():
    """推理解释器候选：环境变量 → 已知 DL2027 → 当前解释器。"""
    out = []
    for key in ("NIGHT_IMU_PY", "NIGHT_IMU_INFER_PY"):
        v = os.environ.get(key)
        if v:
            out.append(v)
    out.extend(KNOWN_INFER_PYTHONS)
    out.append(sys.executable)
    return out


def default_infer_python():
    """返回第一个存在的候选（不保证一定有 torch，页面会 probe）。"""
    for c in infer_python_candidates():
        if c and os.path.isfile(c):
            return c
    return sys.executable


def resolve_infer_python(settings=None):
    s = settings or {}
    manual = str(s.get("infer_python") or "").strip()
    if manual:
        return manual
    return default_infer_python()


def probe_infer_python(python_path, timeout=40):
    """只读探测推理解释器：import torch → 返回 {ok, python, torch, cuda, error}。"""
    py = str(python_path or "").strip()
    if not py or not os.path.isfile(py):
        return {"ok": False, "python": py, "torch": "", "cuda": False,
                "error": "解释器不存在：%s" % py}
    code = ("import json,sys;"
            "d={'python':sys.version.split()[0]};"
            "import torch;d['torch']=torch.__version__;"
            "d['cuda']=bool(torch.cuda.is_available());"
            "print(json.dumps(d))")
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        proc = subprocess.run(
            [py, "-B", "-c", code], capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, env=env, cwd=WORKSPACE,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception as exc:
        return {"ok": False, "python": py, "torch": "", "cuda": False,
                "error": "启动失败：%s" % exc}
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail = "\n".join(msg[-6:]) if msg else "exit %d" % proc.returncode
        return {"ok": False, "python": py, "torch": "", "cuda": False, "error": tail}
    try:
        info = json.loads((proc.stdout or "").strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "python": py, "torch": "", "cuda": False,
                "error": "无法解析探测输出：%s" % (proc.stdout or "")[-200:]}
    info["ok"] = bool(info.get("torch"))
    return info


def infer_subprocess_env():
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"       # 不往项目里写 __pycache__
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    return env


def infer_argv(python_path, run_config, txt_path, out_json, data_csv="",
               checkpoint="", device="cpu"):
    """构造推理子进程 argv（GUI 与测试共用）。"""
    argv = [str(python_path), "-B", "-m", INFER_MODULE, "infer",
            "--run-config", str(run_config),
            "--txt", str(txt_path),
            "--out", str(out_json),
            "--device", str(device or "cpu")]
    if data_csv:
        argv += ["--data-csv", str(data_csv)]
    if checkpoint:
        argv += ["--checkpoint", str(checkpoint)]
    return argv


def list_annot_projects():
    """扫描 data/annot/*/labels_txt，供 ④ 页快速切换标注工程。"""
    out = []
    try:
        names = sorted(os.listdir(ANNOT_ROOT))
    except OSError:
        return out
    for name in names:
        d = os.path.join(ANNOT_ROOT, name)
        labels = os.path.join(d, "labels_txt")
        if not os.path.isdir(labels):
            continue
        try:
            n_txt = len(glob.glob(os.path.join(labels, "*.txt")))
        except OSError:
            n_txt = 0
        out.append({
            "name": name,
            "dir": d,
            "labels_dir": labels,
            "index_meta": os.path.join(d, "index_meta.json"),
            "n_txt": n_txt,
        })
    return out


def find_annot_project_for_txt(txt_path):
    """txt → 所属标注工程（labels_txt 的上一级有 index_meta/json 时）。"""
    if not txt_path:
        return None
    p = os.path.abspath(str(txt_path))
    labels_dir = os.path.dirname(p)
    proj = os.path.dirname(labels_dir)
    if os.path.basename(labels_dir) != "labels_txt":
        return None
    return {"dir": proj, "labels_dir": labels_dir,
            "index_meta": os.path.join(proj, "index_meta.json")}


def slot_count(window_sec):
    return int(round(float(window_sec) * ROWS_PER_SEC))


def load_settings():
    s = dict(DEFAULT_SETTINGS)
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for k in DEFAULT_SETTINGS:
                if k in data:
                    s[k] = data[k]
    except Exception:
        pass
    return s


def save_settings(s):
    try:
        tmp = SETTINGS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({k: s.get(k, DEFAULT_SETTINGS[k]) for k in DEFAULT_SETTINGS},
                      f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp, SETTINGS_FILE)
    except OSError:
        pass


def ensure_dirs():
    for d in (DATA_DIR, ANNOT_ROOT):
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            pass


# ------------------------------------------------------------------ ffmpeg
def _env_paths():
    out = []
    for key in ("SLIDE_FFMPEG", "ANNOTATE_FFMPEG", "MYLABELIMG_FFMPEG"):
        v = os.environ.get(key)
        if v:
            out.append(v)
    return out


def get_ffmpeg():
    cands = _env_paths()
    cands += [os.path.join(APP_ROOT, "ffmpeg", "ffmpeg.exe"),
              os.path.join(APP_ROOT, "ffmpeg.exe")]
    cands += sorted(glob.glob(os.path.join(APP_ROOT, "ffmpeg", "*.exe")))
    try:
        import imageio_ffmpeg
        cands.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return shutil.which("ffmpeg")


def get_ffprobe(ffmpeg=None):
    cands = []
    for key in ("SLIDE_FFPROBE", "ANNOTATE_FFPROBE"):
        v = os.environ.get(key)
        if v:
            cands.append(v)
    ff = ffmpeg or get_ffmpeg()
    if ff:
        d = os.path.dirname(os.path.abspath(ff))
        for name in ("ffprobe.exe", "ffprobe"):
            cands.append(os.path.join(d, name))
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return shutil.which("ffprobe")
