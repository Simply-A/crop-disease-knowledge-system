import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import detection
from backend.app.main import app
from knowledge import class_map, gallery, generator, service
from knowledge.evaluate import evaluate

client = TestClient(app)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('RAG_VECTOR', '0')
    monkeypatch.setattr(generator, 'call_ollama', lambda messages: '')


def picture():
    buf = io.BytesIO()
    Image.new('RGB', (72, 50), 'green').save(buf, format='PNG')
    return {'file': ('test.png', buf.getvalue(), 'image/png')}


def test_bad_upload_and_limits():
    for endpoint in ('/api/detect', '/kb/search/image'):
        assert client.post(endpoint, files={'file': ('a.png', b'not png')}).status_code == 415
    assert client.post('/api/detect?conf=2', files=picture()).status_code == 422
    assert client.post('/api/detect', files={'file': ('huge.png', b'x' * (10485760+1))}).status_code == 413


def test_no_boxes(monkeypatch):
    monkeypatch.setattr(detection, 'predict', lambda image, conf: [])
    res = client.post('/api/detect', files=picture()).json()
    assert (res['width'], res['height'], res['detections']) == (72, 50, [])


def test_missing_model(monkeypatch):
    def unavailable():
        raise ImportError('private path')
    monkeypatch.setattr(detection, 'load_model', unavailable)
    response = client.post('/api/detect', files=picture())
    assert response.status_code == 503 and 'private path' not in response.text


@pytest.mark.parametrize('name', ['bacterial spot', 'early blight', 'healthy', 'late blight',
                                  'leaf mold', 'septoria leaf spot', 'target spot'])
def test_detector_to_knowledge(name):
    det = dict(class_map.resolve_name('tomato ' + name), confidence=.82, bbox=[0, 1, 22, 39], class_id=1)
    res = client.post('/kb/advice', json={'detection': det, 'query': '有哪些症状？'}).json()
    assert res['degraded'] and '[1]' in res['advice']
    assert res['sources'][0]['source'].startswith('https://')
    assert res['disease_name'] == det['disease_name']


def test_evidence_boundaries(monkeypatch):
    for q in ['天气怎么样', '早疫病', '如何编程', '番茄早疫病和晚疫病', '马铃薯晚疫病症状']:
        assert not service.answer(q)['sources']
    assert not service.answer('番茄晚疫病有哪些症状', '番茄早疫病')['sources']
    monkeypatch.setattr(generator, 'call_ollama', lambda messages: '无效引用[18]')
    res = service.answer('番茄晚疫病有哪些症状')
    assert res['degraded'] and '[18]' not in res['advice']
    monkeypatch.setattr(generator, 'call_ollama', lambda messages: '可见不规则水浸状斑。[1]')
    assert not service.answer('番茄晚疫病有哪些症状')['degraded']


def test_kb_inputs():
    for invalid in ({}, {'query':'  '}, {'query':'x', 'image_id':'C:/foo'}, {'disease_name':'晚疫病'},
                    {'query':'x', 'confidence':-1}, {'query':'x', 'top_k_image':0}):
        assert client.post('/kb/advice', json=invalid).status_code == 422
    assert client.post('/kb/reindex').status_code == 404
    assert client.get('/kb/images/no/file.py').status_code == 404
    assert client.post('/kb/search/text', json={'query':'番茄早疫病', 'top_k':-1}).status_code == 422
    hits = client.post('/kb/search/disease', json={'disease_name':'番茄晚疫病'}).json()['text_hits']
    assert hits and all(h['disease_name'] == '番茄晚疫病' for h in hits)


def test_gallery(tmp_path, monkeypatch):
    monkeypatch.setattr(gallery.config, 'IMAGE_DIR', tmp_path)
    folder = tmp_path / 'Tomato___healthy'
    folder.mkdir()
    (folder / 'ref.png').write_bytes(picture()['file'][1])
    gallery.index.cache_clear()
    try:
        hit = client.post('/kb/search/image', files=picture()).json()['image_hits'][0]
        assert hit['similarity'] == 1
        assert client.get('/kb/images/' + hit['image_path']).status_code == 200
    finally:
        gallery.index.cache_clear()


def test_retrieval_regression():
    assert evaluate()['Hit@3'] >= .85
