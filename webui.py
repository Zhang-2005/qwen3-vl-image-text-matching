#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图文匹配评分器 · 本地网页界面。

只新增界面与本地服务，不修改 main.py / image_text_scorer.py。

启动：
    venv\\Scripts\\python.exe webui.py

默认访问：
    http://127.0.0.1:7860
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import os
import shutil
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
SAVES = ROOT / "LlamaFactory" / "saves"
INDEX_FILE = ROOT / "webui" / "index.html"

MAX_UPLOAD = 40 * 1024 * 1024
MAX_TEXTS = 64


# --------------------------------------------------------------------------
# 模型 / 适配器发现
# --------------------------------------------------------------------------
def hf_hub_dir() -> Path:
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        value = os.environ.get(name)
        if value:
            return Path(value)
    hf_home = os.environ.get("HF_HOME")
    base = Path(hf_home) if hf_home else Path.home() / ".cache" / "huggingface"
    return base / "hub"


def scan_adapters() -> list[dict]:
    """扫描 LlamaFactory/saves/<model>/<method>/<run>/adapter_config.json。"""
    items: list[dict] = []
    if not SAVES.is_dir():
        return items
    for config_path in SAVES.glob("*/*/*/adapter_config.json"):
        run_dir = config_path.parent
        if run_dir.name.startswith("checkpoint-"):
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            config = {}
        base_model = config.get("base_model_name_or_path") or run_dir.parent.parent.name
        items.append(
            {
                "id": run_dir.relative_to(ROOT).as_posix(),
                "name": run_dir.name,
                "base_model": str(base_model),
                "mtime": config_path.stat().st_mtime,
            }
        )
    items.sort(key=lambda item: item["mtime"], reverse=True)
    return items


def scan_models() -> list[dict]:
    """已缓存基座 + 适配器声明的基座。"""
    repos: dict[str, bool] = {}
    hub = hf_hub_dir()
    if hub.is_dir():
        for entry in hub.glob("models--*"):
            snapshots = entry / "snapshots"
            if not snapshots.is_dir():
                continue
            try:
                has_snapshot = any(snapshots.iterdir())
            except OSError:
                has_snapshot = False
            if not has_snapshot:
                continue
            repo_id = entry.name[len("models--"):].replace("--", "/")
            repos[repo_id] = True

    adapters = scan_adapters()
    adapter_bases = {adapter["base_model"] for adapter in adapters}
    for adapter in adapters:
        repos.setdefault(adapter["base_model"], False)
    repos.setdefault("Qwen/Qwen3-VL-2B-Instruct", False)

    # 这个演示只使用 Qwen3-VL 系列；同时保留适配器声明的基座，避免误选其他架构
    cached = {
        repo_id: is_cached
        for repo_id, is_cached in repos.items()
        if "Qwen3-VL" in repo_id or repo_id in adapter_bases
    }

    preferred = ["Qwen/Qwen3-VL-2B-Instruct", "Qwen/Qwen3-VL-8B-Instruct"]
    order = {name: index for index, name in enumerate(preferred)}

    models = [
        {"id": repo_id, "label": repo_id.split("/")[-1], "cached": is_cached}
        for repo_id, is_cached in cached.items()
    ]
    models.sort(key=lambda model: (order.get(model["id"], 99), model["id"].lower()))
    return models


def resolve_adapter(relative_path: str) -> Path:
    """把前端传来的相对路径限制在 saves 目录内。"""
    if not relative_path:
        raise HTTPException(status_code=400, detail="适配器路径为空")
    target = (ROOT / relative_path).resolve()
    saves = SAVES.resolve()
    if saves not in target.parents or not (target / "adapter_config.json").is_file():
        raise HTTPException(status_code=400, detail="找不到该微调适配器")
    return target


def make_workdir() -> Path:
    """为一次上传创建临时目录。

    不使用 tempfile.mkdtemp：它按 0o700 建目录，在部分 Windows 受限环境中
    会导致目录内文件无法写入，这里用默认权限 + 随机后缀。
    """
    base = Path(tempfile.gettempdir())
    for _ in range(5):
        candidate = base / f"qwen_score_{uuid.uuid4().hex[:10]}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError("无法创建临时目录")


# --------------------------------------------------------------------------
# 模型生命周期
# --------------------------------------------------------------------------
class LoadJob:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.error: str | None = None


class ModelManager:
    """同一时间只保留一个「基座 + 适配器」，并串行化推理。"""

    def __init__(self) -> None:
        self.device: str | None = None
        self.scorer = None
        self.key: tuple[str, str | None] | None = None
        self.gpu_lock = threading.Lock()  # 覆盖整轮加载 / 整轮判断
        self._job_lock = threading.Lock()
        self._job: LoadJob | None = None
        self._job_key: tuple[str, str | None] | None = None
        self.status: dict = {
            "state": "idle",
            "message": "尚未加载模型",
            "model": None,
            "adapter": None,
            "device": None,
            "seconds": None,
        }

    def ready_for(self, key: tuple[str, str | None]) -> bool:
        return self.scorer is not None and self.key == key

    def snapshot(self) -> dict:
        with self._job_lock:
            return dict(self.status)

    def start_load(self, key: tuple[str, str | None]) -> LoadJob | None:
        with self._job_lock:
            if self.scorer is not None and self.key == key:
                return None
            if self._job is not None and self._job_key == key:
                return self._job
            job = LoadJob()
            self._job = job
            self._job_key = key
        threading.Thread(
            target=self._load, args=(key, job), name="model-loader", daemon=True
        ).start()
        return job

    def _set_status(
        self,
        state: str,
        message: str,
        key: tuple[str, str | None] | None = None,
        device: str | None = None,
        seconds: float | None = None,
    ) -> None:
        with self._job_lock:
            self.status = {
                "state": state,
                "message": message,
                "model": key[0] if key else None,
                "adapter": key[1] if key else None,
                "device": device or self.status.get("device"),
                "seconds": seconds,
            }

    def _release(self) -> None:
        self.scorer = None
        self.key = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _load(self, key: tuple[str, str | None], job: LoadJob) -> None:
        base_model, adapter_path = key
        started = time.time()
        try:
            with self.gpu_lock:
                if self.scorer is not None and self.key == key:
                    return
                self._set_status("loading", f"正在加载 {base_model.split('/')[-1]} …", key)
                self._release()

                # 延迟导入，保证命令行启动时立即可用
                from image_text_scorer import ImageTextScorer

                scorer = ImageTextScorer(
                    base_model=base_model,
                    adapter_path=adapter_path,
                    device=self.device,
                )
                self.scorer = scorer
                self.key = key
                self._set_status(
                    "ready",
                    "模型已就绪",
                    key,
                    device=str(scorer.model.device),
                    seconds=round(time.time() - started, 1),
                )
        except BaseException as exc:  # noqa: BLE001
            traceback.print_exc()
            job.error = f"{type(exc).__name__}: {exc}"
            self._set_status("error", f"模型加载失败：{exc}", key)
        finally:
            with self._job_lock:
                self._job = None
                self._job_key = None
            job.done.set()


MANAGER = ModelManager()


# --------------------------------------------------------------------------
# HTTP 服务
# --------------------------------------------------------------------------
app = FastAPI(title="图文匹配评分台", docs_url=None, redoc_url=None)


def ndjson(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


@app.get("/")
def index() -> FileResponse:
    if not INDEX_FILE.is_file():
        raise HTTPException(status_code=500, detail="缺少 webui/index.html")
    return FileResponse(INDEX_FILE)


@app.get("/api/options")
def api_options() -> dict:
    models = scan_models()
    adapters = [a for a in scan_adapters() if a["base_model"] in {m["id"] for m in models}]
    default_model = adapters[0]["base_model"] if adapters else "Qwen/Qwen3-VL-2B-Instruct"
    if default_model not in {m["id"] for m in models}:
        default_model = models[0]["id"] if models else "Qwen/Qwen3-VL-2B-Instruct"
    return {
        "models": models,
        "adapters": adapters,
        "defaults": {
            "model": default_model,
            "adapter": adapters[0]["id"] if adapters else "",
        },
    }


@app.get("/api/status")
def api_status() -> dict:
    return MANAGER.snapshot()


@app.post("/api/judge")
def api_judge(
    image: UploadFile = File(...),
    texts: str = Form(...),
    model: str = Form(...),
    adapter: str = Form(""),
    image_batch_size: int = Form(1, ge=1, le=MAX_TEXTS),
    texts_per_image: int = Form(1, ge=1, le=MAX_TEXTS),
):
    available = {item["id"] for item in scan_models()}
    if model not in available:
        raise HTTPException(status_code=400, detail=f"未知模型：{model}")
    adapter_path = resolve_adapter(adapter) if adapter else None
    if adapter_path is not None:
        try:
            adapter_config = json.loads(
                (adapter_path / "adapter_config.json").read_text(encoding="utf-8")
            )
        except Exception:
            adapter_config = {}
        adapter_base = adapter_config.get("base_model_name_or_path")
        if adapter_base and str(adapter_base) != model:
            raise HTTPException(
                status_code=400,
                detail=f"该适配器基于 {adapter_base}，与所选模型 {model} 不匹配",
            )

    try:
        parsed = json.loads(texts)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="texts 不是合法 JSON")
    if not isinstance(parsed, list) or not parsed:
        raise HTTPException(status_code=400, detail="至少需要一条描述")
    cleaned: list[str] = []
    for position, text in enumerate(parsed):
        if not isinstance(text, str) or not text.strip():
            raise HTTPException(status_code=400, detail=f"第 {position + 1} 条描述为空")
        cleaned.append(text.strip())
    if len(cleaned) > MAX_TEXTS:
        raise HTTPException(status_code=400, detail=f"一次最多判断 {MAX_TEXTS} 条")

    raw = image.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="图片为空")
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="图片不能超过 40MB")

    try:
        workdir = make_workdir()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"无法创建临时目录：{exc}")
    image_path = workdir / "input.png"
    try:
        with Image.open(io.BytesIO(raw)) as photo:
            if getattr(photo, "is_animated", False):
                photo.seek(0)
            photo = ImageOps.exif_transpose(photo)
            photo.convert("RGB").save(image_path, "PNG")
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(workdir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"无法解析图片：{exc}")

    key = (model, str(adapter_path) if adapter_path else None)
    total = len(cleaned)

    def event_stream():
        started = time.time()
        try:
            if not MANAGER.ready_for(key):
                job = MANAGER.start_load(key)
                if job is not None:
                    yield ndjson(
                        {
                            "type": "stage",
                            "message": f"正在加载 {model.split('/')[-1]}，首次约需 30–60 秒…",
                        }
                    )
                    load_started = time.time()
                    while not job.done.wait(1.0):
                        yield ndjson(
                            {
                                "type": "heartbeat",
                                "elapsed": round(time.time() - load_started, 1),
                            }
                        )
                    if job.error:
                        yield ndjson({"type": "error", "message": job.error[:800]})
                        return

            yield ndjson({"type": "stage", "message": "模型已就绪，开始判断"})

            with MANAGER.gpu_lock:
                scorer = MANAGER.scorer
                if scorer is None or MANAGER.key != key:
                    yield ndjson(
                        {"type": "error", "message": "模型状态已变化，请重新点击开始判断"}
                    )
                    return
                capacity = image_batch_size * texts_per_image
                for start in range(0, total, capacity):
                    batch = cleaned[start:start + capacity]
                    for index in range(start, start + len(batch)):
                        yield ndjson({"type": "progress", "index": index, "total": total})
                    item_started = time.time()
                    try:
                        scores = scorer.predict(image_path, batch, image_batch_size=image_batch_size,
                                                texts_per_image=texts_per_image)
                    except Exception as exc:  # noqa: BLE001
                        traceback.print_exc()
                        yield ndjson(
                            {
                                "type": "error",
                                "index": start,
                                "message": f"第 {start + 1} 至 {start + len(batch)} 条判断失败：{exc}",
                            }
                        )
                        return
                    elapsed = round(time.time() - item_started, 2)
                    for index, score in enumerate(scores, start=start):
                        yield ndjson({"type": "result", "index": index, "score": score, "elapsed": elapsed})

            yield ndjson(
                {
                    "type": "done",
                    "total": total,
                    "elapsed": round(time.time() - started, 1),
                }
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


# --------------------------------------------------------------------------
# 命令行入口
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="图文匹配评分器 · 本地网页界面")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=7860, help="监听端口")
    parser.add_argument("--device", default=None, help="cuda / cpu，默认自动")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = parser.parse_args()

    if not INDEX_FILE.is_file():
        raise SystemExit(f"缺少前端文件：{INDEX_FILE}")

    MANAGER.device = args.device
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{display_host}:{args.port}"

    print("=" * 58)
    print("  图文匹配评分台  ·  Qwen3-VL + LoRA")
    print(f"  地址：{url}")
    print("  停止：Ctrl + C")
    print("=" * 58, flush=True)

    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=False)


if __name__ == "__main__":
    main()
