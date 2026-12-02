# -*- coding: utf-8 -*-
"""大表读写：CSV（编码自适应）+ Excel（.xlsx / .xlsm），扫描与写回共用。

为什么单独成一个模块：原始表在不同机器上可能是 CSV（utf-8 或 GBK 导出）也可能是 Excel，
读写细节集中在这里，上层（core_window 读表、界面）只关心
「给我表头，再一行行给数据」。

约定：
  - iter_rows() 流式读，返回 (表头, 行生成器, 类型, 编码)，每行统一成 list；
  - write_table() 原子写：先写 .tmp 再替换；CSV 沿用原编码，Excel 写成 .xlsx；
  - 认不出的文件（老版 .xls、改了后缀、被 Excel 独占）一律抛 TableError，
    消息写成「该怎么办」的大白话，界面直接弹给用户。
"""
from __future__ import annotations

import csv
import os
import time
from datetime import datetime

ZIP_MAGIC = b"PK\x03\x04"
XLS_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"      # 老版 .xls（复合文档）
XLSX_EXTS = (".xlsx", ".xlsm")
CSV_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030")
INVALID_SHEET_CHARS = '[]:*?/\\'


class TableError(Exception):
    pass


# ------------------------------------------------------------------ 识别
def sniff_kind(path):
    """判断文件类型：'csv' 或 'xlsx'；看不懂的给友好报错。"""
    if not os.path.isfile(path):
        raise TableError("文件不存在：%s" % path)
    ext = os.path.splitext(path)[1].lower()
    try:
        with open(path, "rb") as f:
            head = f.read(8)
    except OSError as exc:
        raise TableError("打不开这个文件（可能正被 Excel 打开占用）：\n%s\n\n%s"
                         % (path, exc))
    if head.startswith(XLS_MAGIC):
        raise TableError(
            "这是老版 Excel（.xls）文件，本程序读不了：\n%s\n\n"
            "请在 Excel 里「另存为」成 .xlsx 或 .csv 再选。" % path)
    if head.startswith(ZIP_MAGIC):
        if ext in XLSX_EXTS:
            return "xlsx"
        raise TableError(
            "这个文件其实是 Excel 工作簿，但后缀是「%s」：\n%s\n\n"
            "把文件名改成 .xlsx（或重新导出成 CSV）再选。" % (ext or "无", path))
    if ext in XLSX_EXTS:
        raise TableError(
            "文件后缀是「%s」，但内容不是 Excel 工作簿（可能只改了后缀）：\n%s\n\n"
            "请把后缀改回去，或重新导出成 .xlsx。" % (ext, path))
    return "csv"


def detect_encoding(path):
    """CSV 编码探测：utf-8-sig → utf-8 → GB18030；都解不开就报友好错误。"""
    for enc in CSV_ENCODINGS:
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                while f.read(1 << 20):
                    pass
            return enc
        except UnicodeDecodeError:
            continue
        except OSError as exc:
            raise TableError("读不了这个文件（可能正被 Excel 打开占用）：\n%s\n\n%s"
                             % (path, exc))
    raise TableError(
        "这个文件既不是 Excel 工作簿，按 utf-8 / GBK 也解不成文本：\n%s\n\n"
        "可能不是 CSV 表格。如果是 Excel，请另存为 .xlsx 或 .csv 再选。" % path)


# ------------------------------------------------------------------ 读
def iter_rows(path, progress=None):
    """流式读表：返回 (表头, 行生成器, 类型, 编码)。

    行生成器不含表头，每行是 list：CSV 给字符串，Excel 给单元格原值（None 保留原样）。
    progress 每 20000 行收到一句「已读 N 行…」。
    """
    kind = sniff_kind(path)
    if kind == "xlsx":
        try:
            import openpyxl
        except ImportError:
            raise TableError("读 Excel 需要 openpyxl，当前环境没装：pip install openpyxl")
        try:
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        except Exception as exc:
            raise TableError("打不开这个 Excel 文件：\n%s\n\n%s" % (path, exc))
        ws = wb[wb.sheetnames[0]]
        sheet_title = ws.title

        def gen():
            try:
                for row in ws.iter_rows(values_only=True):
                    yield list(row)
            finally:
                try:
                    wb.close()
                except Exception:
                    pass
        encoding = "xlsx"
    else:
        encoding = detect_encoding(path)
        sheet_title = None

        def gen():
            try:
                f = open(path, "r", encoding=encoding, newline="")
            except OSError as exc:
                raise TableError("读不了这个文件（可能正被 Excel 打开占用）：\n%s\n\n%s"
                                 % (path, exc))
            with f:
                for row in csv.reader(f):
                    yield list(row)

    rows = gen()
    try:
        header = ["" if c is None else str(c) for c in next(rows)]
    except StopIteration:
        raise TableError("表是空的（没有表头）：%s" % path)

    if kind == "xlsx":
        # Excel 行是稀疏的（行尾空单元格不写进文件），统一补到表头宽度，
        # 免得下游按列取值时忽长忽短。
        ncol = len(header)
        raw = rows

        def pad(it, width=ncol):
            for r in it:
                if len(r) < width:
                    r += [None] * (width - len(r))
                yield r

        rows = pad(raw)

    def body():
        n = 0
        for row in rows:
            n += 1
            if progress and n % 20000 == 0:
                progress("已读 %d 行…" % n)
            yield row

    return header, body(), kind, encoding, sheet_title


# ------------------------------------------------------------------ 写
def safe_sheet_title(name, default="Sheet1"):
    """Excel 工作表名规则：≤31 字符，不能含 []:*?/\\。"""
    s = str(name or default)
    for ch in INVALID_SHEET_CHARS:
        s = s.replace(ch, "_")
    s = s.strip() or default
    return s[:31]


def safe_replace(src, dst, max_retries=5):
    """把 src 替换成 dst；若 dst 被占用，重试/改名/直接覆盖，最后生成时间戳版本。

    返回实际落盘的路径（可能与传入的 dst 不同）。
    """
    if not os.path.exists(dst):
        os.replace(src, dst)
        return dst

    # 1) 重试 os.replace（给云同步/Excel 释放句柄留点时间）
    for i in range(max_retries):
        try:
            os.replace(src, dst)
            return dst
        except PermissionError:
            time.sleep(0.5 * (i + 1))
        except OSError:
            break

    # 2) 尝试去掉只读、备份旧文件后再替换
    try:
        os.chmod(dst, 0o666)
    except OSError:
        pass
    bak = dst + ".bak"
    try:
        if os.path.exists(bak):
            os.remove(bak)
        os.rename(dst, bak)
        os.replace(src, dst)
        return dst
    except OSError:
        pass

    # 3) 尝试删除目标再替换
    try:
        os.remove(dst)
        os.replace(src, dst)
        return dst
    except OSError:
        pass

    # 4) 直接覆盖目标（文件被云同步只读打开时往往仍可写）
    try:
        with open(src, "rb") as sf, open(dst, "wb") as df:
            while True:
                chunk = sf.read(1024 * 1024)
                if not chunk:
                    break
                df.write(chunk)
        try:
            os.remove(src)
        except OSError:
            pass
        return dst
    except OSError:
        pass

    # 5) 最终兜底：生成带时间戳的新版本文件
    base, ext = os.path.splitext(dst)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for suffix in ("", "_1", "_2", "_3"):
        new_dst = "%s_%s%s%s" % (base, ts, suffix, ext)
        if not os.path.exists(new_dst):
            try:
                os.replace(src, new_dst)
                return new_dst
            except OSError:
                continue

    raise OSError("无法替换 %s，目标文件被占用且无法生成新版本" % dst)


def write_table(path, header, rows, kind="csv", encoding="utf-8-sig",
                sheet_title=None, progress=None):
    """写表（原子替换）：kind='xlsx' 用 openpyxl 流式写，否则按 encoding 写 CSV。

    返回 (实际落盘路径, 写入行数)。
    """
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    header = list(header)
    n = 0
    if kind == "xlsx":
        try:
            import openpyxl
        except ImportError:
            raise TableError("写 Excel 需要 openpyxl，当前环境没装：pip install openpyxl")
        wb = openpyxl.Workbook(write_only=True)
        ws = wb.create_sheet(title=safe_sheet_title(sheet_title))
        ws.append(header)
        for row in rows:
            ws.append(list(row))
            n += 1
            if progress and n % 20000 == 0:
                progress("已写出 %d 行…" % n)
        wb.save(tmp)
    else:
        with open(tmp, "w", encoding=encoding, newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for row in rows:
                w.writerow(row)
                n += 1
                if progress and n % 20000 == 0:
                    progress("已写出 %d 行…" % n)
    actual = safe_replace(tmp, path)
    return actual, n
