"""单进程复用同一检测器；上传文件只在内存中处理。"""
from functools import lru_cache
from io import BytesIO
from threading import Lock
from time import perf_counter

from fastapi import APIRouter, HTTPException, Query, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.app.config import settings
from backend.app.core.logging import get_logger
from knowledge.class_map import resolve_name

router = APIRouter(prefix='/api', tags=['图像检测'])
logger = get_logger(__name__)
_inference = Lock()


def read_image(file: UploadFile) -> Image.Image:
    raw = file.file.read(settings.max_upload_bytes + 1)
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(413, '图片超过 10 MB')
    try:
        with Image.open(BytesIO(raw), formats=['JPEG', 'PNG', 'WEBP']) as image:
            if image.width * image.height > settings.max_pixels:
                raise HTTPException(413, '图片超过 2000 万像素')
            if getattr(image, 'is_animated', False):
                raise HTTPException(415, '请上传静态图片')
            return ImageOps.exif_transpose(image).convert('RGB')
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, '图片分辨率过高') from exc
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError) as exc:
        raise HTTPException(415, '请上传有效的 JPG、PNG 或 WebP 图片') from exc


@lru_cache(maxsize=1)
def load_model():
    path = settings.detection_weights
    if not path.is_file() or path.suffix.lower() != '.pt':
        raise HTTPException(503, '检测权重未配置，请检查 DETECTION_WEIGHTS')
    from ultralytics import YOLO
    from training.models.custom_modules import register_modules
    register_modules()
    model = YOLO(str(path))
    classes = [resolve_name(v) for v in model.names.values()]
    if (model.task != 'detect' or not classes
            or any(not item or item['crop_type'] != '番茄' for item in classes)):
        raise HTTPException(503, '权重类别与知识库不匹配，请使用病害检测权重')
    return model


def predict(image, conf):
    with _inference:
        model = load_model()
        result = model.predict(image, device=settings.detection_device, conf=conf,
                               imgsz=640, verbose=False, save=False)[0]
        items = []
        if result.boxes is not None:
            boxes = result.boxes.cpu()
            for cls, score, coords in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True):
                idx = int(cls)
                meta = resolve_name(model.names[idx])
                if not meta:
                    raise HTTPException(503, '未知的模型类别')
                items.append(dict(meta, class_id=idx, confidence=round(score, 5),
                                  bbox=[round(x, 2) for x in coords]))
    return sorted(items, key=lambda x: -x['confidence'])


@router.post('/detect')
def detect(file: UploadFile, conf: float = Query(0.25, ge=0.01, le=1)):
    image = read_image(file)
    start = perf_counter()
    try:
        items = predict(image, conf)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception('推理服务不可用')
        raise HTTPException(503, '推理失败，请核查模型、设备和检测依赖') from exc
    path = settings.detection_weights
    return {'width': image.width, 'height': image.height, 'detections': items,
            'model': path.parent.parent.name if path.parent.name == 'weights' else path.stem,
            'elapsed_ms': round((perf_counter() - start) * 1000, 1)}
