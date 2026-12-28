"""主服务和独立服务共用只读知识接口；重建索引仅通过本机 CLI。"""
from fastapi import APIRouter, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.app.detection import read_image
from . import class_map, config, gallery, ingest
from .retriever import get_retriever

router = APIRouter(prefix='/kb', tags=['知识检索'])


class Request(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    disease_name: str | None = Field(None, min_length=1, max_length=80)
    crop_type: str | None = Field(None, min_length=1, max_length=30)


class TextRequest(Request):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(6, ge=1, le=20)
    doc_types: list[str] | None = Field(None, max_length=10)


class Detection(Request):
    disease_name: str = Field(min_length=1, max_length=80)
    confidence: float | None = Field(None, ge=0, le=1)
    bbox: tuple[float, float, float, float] | None = None
    class_id: int | None = None
    disease_id: str | None = None


class DiseaseRequest(Request):
    query: str | None = Field(None, min_length=1, max_length=500)
    top_k_text: int = Field(6, ge=1, le=20)
    top_k_image: int = Field(5, ge=1, le=10)


class AdviceRequest(DiseaseRequest):
    detection: Detection | None = None
    confidence: float | None = Field(None, ge=0, le=1)


def canonical(name, crop):
    if name is None:
        return None
    meta = class_map.resolve_name(name)
    if not meta or (crop and crop != meta['crop_type']):
        raise HTTPException(422, '类别不明确或作物不匹配，请填写完整病名')
    return meta['disease_name']


@router.get('/health')
@router.get('/stats')
def stats():
    corpus = ingest.collect_text_chunks(False)
    return {'status': 'ok' if corpus['ids'] else 'empty', 'documents': corpus['doc_files'],
            'chunks': len(corpus['ids']), 'images': len(gallery.index()[0]),
            'vector_enabled': config.vector_enabled(),
            'disease_classes': sorted({m['disease_name'] for m in corpus['metadatas']})}


@router.get('/images/{folder}/{filename}')
def reference(folder: str, filename: str):
    root = config.IMAGE_DIR.resolve()
    path = (root / folder / filename).resolve()
    if (not path.is_relative_to(root) or not class_map.resolve_dir(folder)
            or path.suffix.lower() not in ingest.IMAGE_SUFFIX or not path.is_file()
            or path.relative_to(root).as_posix() != f'{folder}/{filename}'):
        raise HTTPException(404, '未找到参考图')
    return FileResponse(path)


@router.post('/search/text')
def text(req: TextRequest):
    hits = get_retriever().retrieve_text(req.query, canonical(req.disease_name, req.crop_type),
                                         req.crop_type, req.doc_types, req.top_k)
    return {'mode': 'text', 'query': req.query, 'count': len(hits), 'hits': hits}


@router.post('/search/disease')
def disease(req: DiseaseRequest):
    name = canonical(req.disease_name, req.crop_type)
    if not name:
        raise HTTPException(422, '请指定病害')
    hits = get_retriever().retrieve_text(req.query or name, name, top_k=req.top_k_text)
    return {'disease_name': name, 'text_hits': hits,
            'image_hits': gallery.similar(None, name, req.top_k_image)[1]}


@router.post('/search/image')
def similar_image(file: UploadFile):
    image = read_image(file)
    try:
        mode, hits = gallery.similar(image)
    except Exception as exc:
        raise HTTPException(503, '图像索引或编码模型不可用，请检查本地配置') from exc
    if not hits:
        raise HTTPException(503, '参考图库尚未建立')
    # 相似度仅供浏览，不能据此给出诊断。
    return {'mode': mode, 'disease_name': None, 'image_hits': hits, 'count': len(hits)}


@router.post('/advice')
def advice(req: AdviceRequest):
    from .service import answer
    name = canonical(req.disease_name, req.crop_type)
    conf = req.confidence
    if req.detection:
        det = req.detection
        detected = canonical(det.disease_name, det.crop_type or req.crop_type)
        meta = class_map.resolve_name(detected)
        if ((name and name != detected) or (req.crop_type and req.crop_type != meta['crop_type'])
                or (det.disease_id and det.disease_id != meta['disease_id'])):
            raise HTTPException(422, '检测结果与指定类别不一致')
        name = detected
        if conf is None:
            conf = det.confidence
    if not req.query and not name:
        raise HTTPException(422, '请输入问题或指定病害')
    if req.crop_type and req.crop_type != '番茄':
        raise HTTPException(422, '当前问答仅支持番茄')
    result = answer(req.query or name, disease_name=name, confidence=conf,
                    top_k=req.top_k_text, image_limit=req.top_k_image)
    result['reference_images'] = result.get('reference_images', [])[:req.top_k_image]
    return result


app = FastAPI(title='农艺知识库')
app.include_router(router)
