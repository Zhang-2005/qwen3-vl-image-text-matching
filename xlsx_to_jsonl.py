# -*- coding: utf-8 -*-
r"""
xlsx / csv  ->  LLaMA-Factory 可训练的 sharegpt 格式 JSONL（图文匹配评分器）

表格约定（默认）：
    第 1 行     表头（脚本会按表头名自动认出 图片 / 文本 / 标签 三列）
    第 1 列     图片文件名，如 2.jpg（也支持 i2/2.jpg 或绝对路径）
    第 2 列     文本描述，如 "垃圾桶"
    第 3 列     标签 1 / 0 / -1
    从第 2 行开始是数据；LIMIT 指定只取前 A 行（即第 2 行到第 A+1 行）
    表里若有 id 列（id,image,text,label），自动识别照样能用，不用改列号

输出每一行（与 image_match_demo.jsonl 一致）：
    {"conversations": [{"from": "human", "value": "<image>\n垃圾桶"},
                       {"from": "gpt",   "value": "1"}],
     "images": ["D:/.../train_x2/2.jpg"],
     "system": "..."}        # 只有带 system 的文件才有这个键

用法（两种都可以）：
    1. 直接改下面「配置区」的变量，然后双击运行 / python xlsx_to_jsonl.py
    2. 命令行覆盖：
       python xlsx_to_jsonl.py --xlsx 表格.xlsx --image-dir 图片目录 --limit 3000
       python xlsx_to_jsonl.py --xlsx 表格.xlsx --mode nosystem --limit 60
       python xlsx_to_jsonl.py --xlsx 表格.xlsx --dry-run      # 只体检：缺图/坏标签/行数
       python xlsx_to_jsonl.py --xlsx 表格.xlsx --dataset-info ...\\data\\dataset_info.json

只依赖标准库；若装了 openpyxl 会自动优先用它（--reader stdlib 可强制走内置解析）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

# ============================== 配置区 ==============================
# 图片文件夹（只写目录，脚本内部会拼上表格里的文件名）
IMAGE_DIR = r"D:\VAULT\机器学习\qwen微调\dataset\train_x2"

# xlsx 或 csv 路径
TABLE_PATH = r"D:\VAULT\机器学习\qwen微调\dataset\train_x2_v2.xlsx"

# 取前 A 行数据（第 2 行 ~ 第 A+1 行）；None = 整张表都要。
# 例：只跑前 60 行就写 60；跑全部写 None 或命令行 --limit -1
LIMIT = 12000
LIMIT: int | None = None

# 数据从第几行开始（1 表示表里没有表头）
START_ROW = 2

# 三列的位置（从 1 开始数）。None = 先按表头名自动识别，识别不到再用 1/2/3。
# 表头是 id,image,text,label 的四列表会自动识别成 2/3/4。
IMAGE_COL: int | None = None
TEXT_COL: int | None = None
LABEL_COL: int | None = None

# 输出目录；空字符串 = 和表格同一个文件夹
OUT_DIR = ""

# 输出文件名前缀；空字符串 = 用表格文件名去掉后缀
OUT_PREFIX = ""

# both = 同时出「带 system」和「不带 system」两个文件；也可 system / nosystem
MODE = "both"

# 系统提示词
SYSTEM_PROMPT = (
    "你是图文匹配评分器。根据图片和用户给出的简短描述判断是否符合。"
    "完全符合只输出1，明确不符合只输出-1，无法判断只输出0。"
    "严禁输出解释、JSON、坐标或其他内容。"
)
# ====================================================================

VALID_LABELS = {"1", "-1", "0"}
MEDIA_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}

# 表头自动识别用的别名（小写比较）
COLUMN_ALIASES = {
    "image": {"image", "img", "pic", "photo", "filename", "file_name", "file",
              "图片", "图像", "图片名", "文件名", "图片路径", "路径"},
    "text": {"text", "caption", "description", "desc", "sentence", "prompt", "query",
             "content", "文本", "描述", "描述文本", "文本描述", "句子", "内容"},
    "label": {"label", "score", "target", "rating", "answer", "标签", "分数", "答案", "标注"},
}

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


# ------------------------------------------------------------------ 读表格
def _col_index(ref: str) -> int:
    """'C12' -> 3"""
    m = re.match(r"([A-Z]+)", ref)
    if not m:
        return 1
    n = 0
    for ch in m.group(1):
        n = n * 26 + (ord(ch) - 64)
    return n


def _first_sheet_path(z: zipfile.ZipFile) -> str:
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    sheet = wb.find(f"{NS}sheets/{NS}sheet")
    if sheet is None:
        return "xl/worksheets/sheet1.xml"
    rid = sheet.get(f"{R_NS}id")
    if rid and "xl/_rels/workbook.xml.rels" in z.namelist():
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        for rel in rels.findall(f"{PKG_REL}Relationship"):
            if rel.get("Id") == rid:
                target = (rel.get("Target") or "").replace("\\", "/").lstrip("/")
                if not target.startswith("xl/"):
                    target = "xl/" + target
                return target
    return "xl/worksheets/sheet1.xml"


def load_grid_stdlib(path: Path, max_col: int = 32) -> dict[int, list[str]]:
    """不依赖 openpyxl，直接解析 xlsx 里的 XML。返回 {行号(1起): [单元格文本]}。"""
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{NS}t")))

        root = ET.fromstring(z.read(_first_sheet_path(z)))
        data = root.find(f"{NS}sheetData")
        grid: dict[int, list[str]] = {}
        if data is None:
            return grid

        for row in data.findall(f"{NS}row"):
            rnum = int(row.get("r")) if row.get("r") else len(grid) + 1
            cells = [""] * max_col
            for c in row.findall(f"{NS}c"):
                ci = _col_index(c.get("r") or "A")
                if ci > max_col:
                    continue
                t = c.get("t")
                if t == "inlineStr":
                    node = c.find(f"{NS}is")
                    val = "".join(x.text or "" for x in node.iter(f"{NS}t")) if node is not None else ""
                else:
                    v = c.find(f"{NS}v")
                    val = v.text if v is not None and v.text is not None else ""
                    if t == "s" and val != "":
                        try:
                            val = shared[int(val)]
                        except (ValueError, IndexError):
                            val = ""
                cells[ci - 1] = val
            grid[rnum] = cells
        return grid


def load_grid_openpyxl(path: Path) -> dict[int, list[str]]:
    import openpyxl  # noqa: F401

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    grid: dict[int, list[str]] = {}
    guess = 0
    try:
        for row in ws.iter_rows():
            if not row:
                continue
            guess += 1
            # 行首可能是 EmptyCell（没有 .row 属性），退回行号递增
            rnums = [c.row for c in row if getattr(c, "row", None)]
            rnum = rnums[0] if rnums else guess
            vals = ["" if getattr(c, "value", None) is None else str(c.value) for c in row]
            if len(vals) < 32:
                vals += [""] * (32 - len(vals))
            grid[rnum] = vals
    finally:
        wb.close()
    return grid


def load_grid_csv(path: Path) -> dict[int, list[str]]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise SystemExit(f"无法识别 CSV 编码: {path}")

    grid: dict[int, list[str]] = {}
    for i, row in enumerate(csv.reader(text.splitlines()), 1):
        grid[i] = list(row) + [""] * (32 - len(row))
    return grid


def load_grid(path: Path, reader: str = "auto") -> dict[int, list[str]]:
    ext = path.suffix.lower()
    if ext in {".csv", ".tsv"}:
        return load_grid_csv(path)
    if ext not in {".xlsx", ".xlsm"}:
        raise SystemExit(f"只支持 .xlsx / .xlsm / .csv，收到: {path.name}")

    if reader in ("auto", "openpyxl"):
        try:
            return load_grid_openpyxl(path)
        except ImportError:
            if reader == "openpyxl":
                raise SystemExit("你指定了 --reader openpyxl，但当前环境没装 openpyxl。")
            print("[i] 没装 openpyxl，改用内置 XML 解析。")
    return load_grid_stdlib(path)


# ------------------------------------------------------------------ 取值
def cell(grid: dict[int, list[str]], rnum: int, col: int) -> str:
    row = grid.get(rnum)
    if not row or col - 1 >= len(row):
        return ""
    return str(row[col - 1]).strip()


def norm_label(raw: str) -> str | None:
    s = raw.strip().replace("＋", "+")
    if s == "":
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    if f == 1:
        return "1"
    if f == -1:
        return "-1"
    if f == 0:
        return "0"
    return None


def norm_text(raw: str) -> tuple[str, bool]:
    """换行/制表符压成空格；去掉可能破坏 <image> 计数的字面量。返回 (文本, 是否含 image 标记)"""
    had_image_tag = "<image>" in raw
    text = raw.replace("<image>", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text, had_image_tag


def resolve_image(image_dir: Path, raw: str) -> Path:
    s = raw.strip().replace("\\", "/")
    p = Path(s)
    if p.is_absolute():
        return p
    return image_dir / s


def detect_columns(grid: dict[int, list[str]], header_row: int) -> dict[str, int] | None:
    """按表头名猜列号，猜不齐就返回 None。"""
    row = grid.get(header_row) or []
    found: dict[str, int] = {}
    for idx, val in enumerate(row, 1):
        v = str(val).strip().lower()
        if not v:
            continue
        for key, aliases in COLUMN_ALIASES.items():
            if v in aliases and key not in found:
                found[key] = idx
    return found if {"image", "text", "label"} <= set(found) else None


def resolve_columns(
    grid: dict[int, list[str]],
    start_row: int,
    image_col: int | None,
    text_col: int | None,
    label_col: int | None,
) -> tuple[int, int, int, str]:
    """返回 (图片列, 文本列, 标签列, 说明)。显式指定的优先。"""
    if image_col is not None and text_col is not None and label_col is not None:
        return image_col, text_col, label_col, "命令行/配置指定"

    if start_row > 1:
        detected = detect_columns(grid, start_row - 1)
        if detected:
            return (
                image_col or detected["image"],
                text_col or detected["text"],
                label_col or detected["label"],
                f"按第 {start_row - 1} 行表头自动识别",
            )

    return (
        image_col or 1,
        text_col or 2,
        label_col or 3,
        "未识别到表头，按默认 1/2/3 列",
    )


# ------------------------------------------------------------------ 输出
def build_record(
    image_posix: str, text: str, label: str, with_system: bool, system_prompt: str = SYSTEM_PROMPT
) -> dict:
    rec = {
        "conversations": [
            {"from": "human", "value": f"<image>\n{text}"},
            {"from": "gpt", "value": label},
        ],
        "images": [image_posix],
    }
    if with_system:
        rec["system"] = system_prompt
    return rec


def register_dataset_info(info_path: Path, entries: list[tuple[str, Path, bool, Path]]) -> None:
    """把数据集追加进 dataset_info.json（先备份）。entries: (key, jsonl, has_system, dataset_dir)"""
    if not info_path.is_file():
        raise SystemExit(f"找不到 dataset_info.json: {info_path}")
    backup = info_path.with_name(info_path.name + ".bak")
    shutil.copyfile(info_path, backup)

    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)

    data_dir = info_path.parent
    added, skipped = [], []
    for key, jsonl, has_system, _ in entries:
        rel = os.path.relpath(jsonl.resolve(), data_dir.resolve())
        file_name = rel.replace("\\", "/")
        if file_name.startswith(".."):
            file_name = jsonl.resolve().as_posix()  # 跨盘符/目录外 -> 用绝对路径
        item = {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
        }
        if has_system:
            item["columns"]["system"] = "system"
        if key in info:
            if info[key].get("file_name") == file_name:
                skipped.append(key)
                continue
            print(f"[!] dataset_info 里已有同名 key 且路径不同，跳过: {key}")
            skipped.append(key)
            continue
        info[key] = item
        added.append(key)

    if not added:
        print(f"[i] 没有新增条目（备份仍在 {backup.name}）")
        return

    with open(info_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[+] dataset_info 已更新: {info_path}")
    print(f"    新增: {', '.join(added)}")
    if skipped:
        print(f"    跳过(已存在): {', '.join(skipped)}")
    print(f"    备份: {backup.name}")


# ------------------------------------------------------------------ 主流程
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="把 xlsx/csv（图片名 / 文本 / 标签）转成 LLaMA-Factory 的 sharegpt JSONL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--xlsx", "--table", dest="table", default=TABLE_PATH, help="表格文件（.xlsx/.xlsm/.csv）")
    ap.add_argument("--image-dir", default=IMAGE_DIR, help="图片文件夹")
    ap.add_argument("--limit", type=int, default=LIMIT, help="只取前 A 行数据；-1 表示全部")
    ap.add_argument("--start-row", type=int, default=START_ROW, help="数据起始行号（有表头就是 2）")
    ap.add_argument("--image-col", type=int, default=IMAGE_COL, help="图片名列号(1起)，不填则按表头自动识别")
    ap.add_argument("--text-col", type=int, default=TEXT_COL, help="文本列号(1起)，不填则按表头自动识别")
    ap.add_argument("--label-col", type=int, default=LABEL_COL, help="标签列号(1起)，不填则按表头自动识别")
    ap.add_argument("--out-dir", default=OUT_DIR, help="输出目录，空=表格同目录")
    ap.add_argument("--out-prefix", default=OUT_PREFIX, help="输出文件名前缀，空=表格文件名")
    ap.add_argument("--mode", choices=["both", "system", "nosystem"], default=MODE, help="输出哪几个文件")
    ap.add_argument("--system", dest="system_prompt", default=SYSTEM_PROMPT, help="system 提示词")
    ap.add_argument("--reader", choices=["auto", "openpyxl", "stdlib"], default="auto", help="xlsx 解析器")
    ap.add_argument("--keep-missing", action="store_true", help="图片不存在也照样写入（默认跳过并告警）")
    ap.add_argument("--dataset-info", default="", help="可选：把结果登记进 dataset_info.json（会给该文件做 .bak 备份）")
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    args = ap.parse_args(argv)

    table = Path(args.table)
    image_dir = Path(args.image_dir)
    if not table.is_file():
        raise SystemExit(f"找不到表格: {table}")
    if not image_dir.is_dir():
        raise SystemExit(f"找不到图片文件夹: {image_dir}")

    limit = None if args.limit is None or args.limit < 0 else args.limit
    if limit == 0:
        raise SystemExit("--limit 0 没有意义")

    t0 = time.time()
    grid = load_grid(table, args.reader)
    max_row = max(grid) if grid else 0
    end_row = max_row if limit is None else min(args.start_row + limit - 1, max_row)

    image_col, text_col, label_col, col_note = resolve_columns(
        grid, args.start_row, args.image_col, args.text_col, args.label_col
    )
    print(f"表格: {table}")
    print(f"  行数(含表头): {max_row} | 数据范围: 第 {args.start_row} ~ {end_row} 行"
          f" | 最多 {end_row - args.start_row + 1} 条")
    print(f"  列映射: 图片={image_col} 文本={text_col} 标签={label_col}  ({col_note})")

    image_dir_abs = image_dir.resolve()
    stem = args.out_prefix or table.stem
    out_dir = Path(args.out_dir) if args.out_dir else table.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    if args.mode in ("both", "system"):
        paths["system"] = out_dir / f"{stem}_system.jsonl"
    if args.mode in ("both", "nosystem"):
        paths["nosystem"] = out_dir / f"{stem}_nosystem.jsonl"

    stats = Counter()
    labels = Counter()
    per_image = Counter()
    seen: dict[Path, str] = {}
    missing_samples: list[str] = []
    bad_label_samples: list[tuple[int, str]] = []

    handles = {} if args.dry_run else {k: open(p, "w", encoding="utf-8", newline="\n") for k, p in paths.items()}
    try:
        for rnum in range(args.start_row, end_row + 1):
            raw_img = cell(grid, rnum, image_col)
            raw_text = cell(grid, rnum, text_col)
            raw_label = cell(grid, rnum, label_col)

            if not raw_img and not raw_text and not raw_label:
                stats["blank_rows"] += 1
                continue

            label = norm_label(raw_label)
            if label is None:
                stats["bad_label"] += 1
                if len(bad_label_samples) < 5:
                    bad_label_samples.append((rnum, raw_label))
                continue

            text, had_tag = norm_text(raw_text)
            if had_tag:
                stats["text_had_image_tag"] += 1
            if not text:
                stats["empty_text"] += 1
                continue

            img_path = resolve_image(image_dir_abs, raw_img)
            if not img_path.is_file():
                stats["missing_image"] += 1
                if len(missing_samples) < 5:
                    missing_samples.append(f"第{rnum}行: {raw_img} -> {img_path}")
                if not args.keep_missing:
                    continue
            elif img_path.suffix.lower() not in MEDIA_EXTS:
                stats["odd_ext"] += 1

            key = img_path.resolve()
            if key not in seen:
                seen[key] = key.as_posix()
            posix = seen[key]

            if not args.dry_run:
                if "system" in handles:
                    handles["system"].write(
                        json.dumps(build_record(posix, text, label, True, args.system_prompt), ensure_ascii=False) + "\n"
                    )
                if "nosystem" in handles:
                    handles["nosystem"].write(
                        json.dumps(build_record(posix, text, label, False, args.system_prompt), ensure_ascii=False) + "\n"
                    )

            stats["written"] += 1
            labels[label] += 1
            per_image[posix] += 1
    finally:
        for h in handles.values():
            h.close()

    # ---------------- 统计 ----------------
    print("\n===== 结果 =====")
    print(f"写入条数     : {stats['written']}")
    print(f"覆盖图片数   : {len(per_image)}")
    print(f"每图条数分布 : {dict(Counter(per_image.values()))}")
    print(f"标签分布     : {dict(labels)}")
    print(f"跳过-空行    : {stats['blank_rows']}")
    print(f"跳过-空文本  : {stats['empty_text']}")
    print(f"跳过-非法标签: {stats['bad_label']} {bad_label_samples if bad_label_samples else ''}")
    print(f"跳过-缺图片  : {stats['missing_image']}")
    if missing_samples:
        print("  缺图示例:")
        for s in missing_samples:
            print(f"    {s}")
    if stats["text_had_image_tag"]:
        print(f"[!] {stats['text_had_image_tag']} 条文本里含 <image>，已剔除该字面量（否则图片 token 数会对不上）")
    if stats["odd_ext"]:
        print(f"[!] {stats['odd_ext']} 条图片后缀不是常见格式，请确认")

    if args.dry_run:
        print("\n[dry-run] 没有写文件。")
        return 0

    print("\n已写出:")
    for k, p in paths.items():
        size = p.stat().st_size / 1048576
        print(f"  [{k:8s}] {p}  ({size:.2f} MB)")

    if args.dataset_info:
        entries = []
        for k, p in paths.items():
            entries.append((f"{stem}_{k}", p, k == "system", out_dir))
        register_dataset_info(Path(args.dataset_info), entries)

    print(f"\n耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
