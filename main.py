import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
import io
import os
import string
from typing import Iterator, Optional

import ddddocr
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
import onnxruntime as ort
from PIL import Image, ImageOps
import uvicorn

# ---- 运行参数配置（均可通过环境变量覆盖） ----
CAPTCHA_LENGTH = int(os.getenv("CAPTCHA_LENGTH", "6"))
CPU_WORKERS = max(0, int(os.getenv("CPU_WORKERS", "3")))
CPU_INTRA_THREADS = max(1, int(os.getenv("CPU_INTRA_THREADS", "2")))
GPU_WORKERS = max(0, int(os.getenv("GPU_WORKERS", "1")))
QUEUE_MAXSIZE = max(1, int(os.getenv("QUEUE_MAXSIZE", "1000")))
FALLBACK_MAX_QUEUE = max(0, int(os.getenv("FALLBACK_MAX_QUEUE", "20")))

# ddddocr 1.6.1 的 set_ranges(int) 为字符集前缀切片，且为 argmax 后置过滤；
# beta 模型对大写字母常输出小写索引，因此内部保留 0-9a-zA-Z 识别，再统一归一化为大写 0-9A-Z
ALNUM_CHARSET = string.digits + string.ascii_lowercase + string.ascii_uppercase
UPPER_ALNUM_SET = frozenset(string.digits + string.ascii_uppercase)


def _normalize_result(raw: str) -> str:
    """统一转为大写并仅保留 0-9A-Z 字符"""
    return "".join(ch for ch in raw.upper() if ch in UPPER_ALNUM_SET)


def configure_ocr(ocr: ddddocr.DdddOcr) -> None:
    """将 OCR 字符集限定为 0-9a-zA-Z，并冻结索引表避免并发竞态与重复扫描"""
    ocr.set_ranges(ALNUM_CHARSET)
    engine = getattr(ocr, "ocr_engine", None)
    cm = getattr(engine, "charset_manager", None)
    if cm is not None and hasattr(cm, "_update_valid_indices"):
        cm._update_valid_indices = lambda: None


def _create_cpu_ocr(intra_threads: int) -> ddddocr.DdddOcr:
    """创建 CPU OCR 实例并锁定 ONNX 线程数，避免多 worker 线程争抢"""
    ocr = ddddocr.DdddOcr(beta=True, use_gpu=False, show_ad=False)
    configure_ocr(ocr)
    model_path = os.path.join(os.path.dirname(ddddocr.__file__), "common.onnx")
    engine = getattr(ocr, "ocr_engine", None)
    if engine is not None and os.path.exists(model_path):
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, intra_threads)
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        ort.set_default_logger_severity(3)
        engine.session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
    return ocr


def _create_gpu_ocr() -> ddddocr.DdddOcr:
    ocr = ddddocr.DdddOcr(beta=True, use_gpu=True, show_ad=False)
    configure_ocr(ocr)
    return ocr


def _to_white_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img.copy()
    rgba = img.convert("RGBA")
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.split()[3])
    return bg


def _to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _otsu_threshold(gray: Image.Image, default: int = 160) -> int:
    hist = gray.histogram()
    total = sum(hist)
    if total <= 0:
        return default
    sum_all = sum(i * h for i, h in enumerate(hist))
    sum_bg = 0.0
    weight_bg = 0
    best_var = -1.0
    best_thresh = default
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_all - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_thresh = t
    return best_thresh


def _iter_preprocessed_variants(contents: bytes) -> Iterator[bytes]:
    """按开销从低到高生成白底、2×放大、自动对比度、Otsu 二值化变体"""
    with Image.open(io.BytesIO(contents)) as raw_img:
        white_rgb = _to_white_rgb(raw_img)

    # 1. 白底合成 RGB（消除 GIF/RGBA 透明背景噪点）
    yield _to_png_bytes(white_rgb)

    # 2. 2× Lanczos 放大（分离紧凑的 6 位字符）
    w, h = white_rgb.size
    upscaled = white_rgb.resize((max(1, w * 2), max(1, h * 2)), Image.Resampling.LANCZOS)
    yield _to_png_bytes(upscaled)

    # 3. 2× 灰度 + 自动对比度增强
    gray_contrast = ImageOps.autocontrast(upscaled.convert("L"))
    yield _to_png_bytes(gray_contrast)

    # 4. 2× 灰度 Otsu 自适应二值化
    thresh = _otsu_threshold(gray_contrast)
    binary = gray_contrast.point(lambda p: 255 if p > thresh else 0, mode="1").convert("L")
    yield _to_png_bytes(binary)


def classify_with_length(
    ocr: ddddocr.DdddOcr,
    contents: bytes,
    target_length: int,
    allow_fallback: bool = True,
) -> str:
    """优先直接识别；高并发排队超过阈值时跳过多变体重试，确保吞吐不被放大"""
    primary = _normalize_result(ocr.classification(contents))
    if not allow_fallback or target_length <= 0 or len(primary) == target_length:
        return primary

    try:
        for variant_bytes in _iter_preprocessed_variants(contents):
            candidate = _normalize_result(ocr.classification(variant_bytes))
            if len(candidate) == target_length:
                return candidate
    except Exception:
        return primary

    return primary


@dataclass
class _OCRWorker:
    label: str
    ocr: ddddocr.DdddOcr
    executor: ThreadPoolExecutor


class OCRWorkerPool:
    """基于共享 asyncio.Queue 的动态抢占式 OCR Worker 池（每个实例独占单线程执行器）"""

    def __init__(self) -> None:
        self.queue: Optional[asyncio.Queue] = None
        self.workers: list[_OCRWorker] = []
        self.tasks: list[asyncio.Task] = []

    @property
    def worker_labels(self) -> list[str]:
        return [w.label for w in self.workers]

    async def start(self) -> None:
        cpu_count = CPU_WORKERS
        gpu_count = GPU_WORKERS
        if cpu_count + gpu_count <= 0:
            cpu_count = 1

        self.queue = asyncio.Queue(maxsize=QUEUE_MAXSIZE)
        self.workers = []
        self.tasks = []

        warmup_bytes = _to_png_bytes(Image.new("RGB", (120, 28), (255, 255, 255)))

        for i in range(1, gpu_count + 1):
            label = f"GPU-{i}"
            print(f"[启动] 正在加载 OCR 模型（{label}）...", flush=True)
            ocr = _create_gpu_ocr()
            ocr.classification(warmup_bytes)
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"ocr-{label}")
            self.workers.append(_OCRWorker(label=label, ocr=ocr, executor=executor))
            print(f"[启动] OCR 模型（{label}）加载并预热完成", flush=True)

        for i in range(1, cpu_count + 1):
            label = f"CPU-{i}"
            print(
                f"[启动] 正在加载 OCR 模型（{label}, intra_op={CPU_INTRA_THREADS}, inter_op=1）...",
                flush=True,
            )
            ocr = _create_cpu_ocr(CPU_INTRA_THREADS)
            ocr.classification(warmup_bytes)
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"ocr-{label}")
            self.workers.append(_OCRWorker(label=label, ocr=ocr, executor=executor))
            print(f"[启动] OCR 模型（{label}）加载并预热完成", flush=True)

        for worker in self.workers:
            self.tasks.append(asyncio.create_task(self._worker_loop(worker), name=f"worker-{worker.label}"))

        print(
            f"[启动] Worker 池就绪: {self.worker_labels}, queue_maxsize={QUEUE_MAXSIZE}, "
            f"fallback_max_queue={FALLBACK_MAX_QUEUE}, default_length={CAPTCHA_LENGTH}",
            flush=True,
        )

    async def stop(self) -> None:
        if self.queue is not None:
            while not self.queue.empty():
                try:
                    item = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if item is not None:
                    _, _, future = item
                    if not future.done():
                        future.set_exception(RuntimeError("服务正在关闭"))
                self.queue.task_done()

        for task in self.tasks:
            task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)

        for worker in self.workers:
            worker.executor.shutdown(wait=False, cancel_futures=True)

        self.tasks.clear()
        self.workers.clear()
        self.queue = None
        print("[关闭] Worker 池已释放", flush=True)

    async def _worker_loop(self, worker: _OCRWorker) -> None:
        loop = asyncio.get_running_loop()
        assert self.queue is not None
        while True:
            job = await self.queue.get()
            try:
                if job is None:
                    return
                contents, target_length, future = job
                if future.cancelled():
                    continue
                allow_fallback = self.queue.qsize() <= FALLBACK_MAX_QUEUE
                try:
                    result = await loop.run_in_executor(
                        worker.executor,
                        classify_with_length,
                        worker.ocr,
                        contents,
                        target_length,
                        allow_fallback,
                    )
                except Exception as exc:
                    if not future.done():
                        future.set_exception(exc)
                else:
                    if not future.done():
                        future.set_result((result, worker.label))
            finally:
                self.queue.task_done()


pool = OCRWorkerPool()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await pool.start()
    try:
        yield
    finally:
        await pool.stop()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    return JSONResponse(
        content={
            "status": "ok",
            "workers": pool.worker_labels,
            "worker_count": len(pool.worker_labels),
            "queue_size": pool.queue.qsize() if pool.queue is not None else 0,
            "queue_maxsize": QUEUE_MAXSIZE,
            "config": {
                "captcha_length": CAPTCHA_LENGTH,
                "cpu_workers": CPU_WORKERS,
                "cpu_intra_threads": CPU_INTRA_THREADS,
                "gpu_workers": GPU_WORKERS,
                "fallback_max_queue": FALLBACK_MAX_QUEUE,
            },
        }
    )


@app.post("/ocr")
async def recognize_captcha(
    file: UploadFile = File(...),
    length: int = Query(default=CAPTCHA_LENGTH, ge=0, description="期望验证码字符长度，0 表示不限制"),
):
    """接收图片文件，入队交由空闲最快 Worker 识别并返回大写 0-9A-Z 结果"""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="仅支持图片文件")

    contents = await file.read()

    if not contents:
        raise HTTPException(status_code=400, detail="文件为空")

    if pool.queue is None:
        raise HTTPException(status_code=503, detail="服务尚未就绪，请稍后重试")

    loop = asyncio.get_running_loop()
    future: asyncio.Future[tuple[str, str]] = loop.create_future()

    try:
        pool.queue.put_nowait((contents, length, future))
    except asyncio.QueueFull as exc:
        raise HTTPException(status_code=503, detail="服务繁忙，队列已满，请稍后重试") from exc

    try:
        result, label = await future
    except asyncio.CancelledError:
        future.cancel()
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"图片识别失败: {exc}") from exc

    return JSONResponse(
        content={
            "result": result,
            "model": label,
            "length": len(result),
            "expected_length": length,
            "matched": length <= 0 or len(result) == length,
        }
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, backlog=2048, timeout_keep_alive=15)
