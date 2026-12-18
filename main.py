import asyncio
import io
import itertools
import os
import string
from typing import Iterator

import ddddocr
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps
import uvicorn

app = FastAPI()

# 同时进行的 OCR 请求数上限
MAX_OCR_CONCURRENT = 10
ocr_semaphore = asyncio.Semaphore(MAX_OCR_CONCURRENT)

# 目标验证码字符长度（默认 6 位；传 0 可关闭按长度触发的预处理重试）
CAPTCHA_LENGTH = int(os.getenv("CAPTCHA_LENGTH", "6"))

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


# ---- 加载两个 OCR 实例：GPU + CPU ----
print("[启动] 正在加载 OCR 模型（GPU）...")
ocr_gpu = ddddocr.DdddOcr(beta=True, use_gpu=True)
configure_ocr(ocr_gpu)
print("[启动] OCR 模型（GPU）加载完成（字符集已限定为 0-9a-zA-Z）")

print("[启动] 正在加载 OCR 模型（CPU）...")
ocr_cpu = ddddocr.DdddOcr(beta=True, use_gpu=False)
configure_ocr(ocr_cpu)
print("[启动] OCR 模型（CPU）加载完成（字符集已限定为 0-9a-zA-Z）")

# 轮询分发：GPU → CPU → GPU → CPU ...
ocr_instances = itertools.cycle([("GPU", ocr_gpu), ("CPU", ocr_cpu)])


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


def classify_with_length(ocr: ddddocr.DdddOcr, contents: bytes, target_length: int) -> str:
    """优先直接识别；仅当结果长度与期望不符时执行轻量预处理重试，输出统一归一化为大写 0-9A-Z"""
    primary = _normalize_result(ocr.classification(contents))
    if target_length <= 0 or len(primary) == target_length:
        return primary

    try:
        for variant_bytes in _iter_preprocessed_variants(contents):
            candidate = _normalize_result(ocr.classification(variant_bytes))
            if len(candidate) == target_length:
                return candidate
    except Exception:
        return primary

    return primary


@app.post("/ocr")
async def recognize_captcha(
    file: UploadFile = File(...),
    length: int = Query(default=CAPTCHA_LENGTH, ge=0, description="期望验证码字符长度，0 表示不限制"),
):
    """接收图片文件，返回 OCR 识别结果"""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="仅支持图片文件")

    contents = await file.read()

    if not contents:
        raise HTTPException(status_code=400, detail="文件为空")

    # 轮询选取一个 OCR 实例
    label, ocr = next(ocr_instances)

    # 推入线程执行，避免阻塞事件循环
    async with ocr_semaphore:
        try:
            result = await asyncio.to_thread(classify_with_length, ocr, contents, length)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"图片识别失败: {e}") from e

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
    uvicorn.run(app, host="0.0.0.0", port=8000)
