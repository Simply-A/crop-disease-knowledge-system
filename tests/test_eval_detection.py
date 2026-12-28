from types import SimpleNamespace

import pytest
import yaml

from training.scripts.evaluate_detection import class_scores, match, new_run, parse_args, stage


def test_args_and_unique_output(tmp_path):
    weights, data = tmp_path / 'best.pt', tmp_path / 'data.yaml'
    weights.touch()
    data.touch()
    argv = ['--weights', str(weights), '--data', str(data)]
    assert parse_args(argv).split == 'test'
    with pytest.raises(SystemExit):
        parse_args(argv + ['--match-iou', '1.1'])
    with pytest.raises(SystemExit):
        parse_args(['--weights', str(data), '--data', str(data)])
    first = new_run(tmp_path)
    assert new_run(tmp_path) != first and first.exists()


def test_isolated_split(tmp_path):
    data = tmp_path / 'data.yaml'
    data.write_text('test: images/test\nnames: [a]\ndownload: ignored\n', encoding='utf-8')
    for path in ['images/test/a.jpg', 'labels/test/a.txt', 'labels/test.cache']:
        src = tmp_path / path
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(b'original')
    out = tmp_path / 'out'
    local, source, count, _ = stage(data, 'test', out, {'jpg'})
    cfg = yaml.safe_load(local.read_text(encoding='utf-8'))
    assert count == 1 and cfg['path'] == str(out) and 'download' not in cfg
    assert not (out / 'labels/test.cache').exists()
    (out / 'images/test/a.jpg').write_bytes(b'changed')
    assert (source / 'a.jpg').read_bytes() == b'original'


def test_duplicate_wrong_class_and_thresholds():
    truth = [{'class_id': 0}, {'class_id': 1}]
    pred = [{'class_id': 0, 'conf': c} for c in [0.3, 0.9, 0.25, 0.1]]
    fp, fn = match(pred, truth, [[1, 0], [0.5, 0], [0, 1], [0, 0]], 0.25, 0.5)
    assert fp == [pred[0], pred[2]] and fn == [truth[1]]


def test_empty_sides():
    pred = [{'class_id': 0, 'conf': 1}]
    truth = [{'class_id': 0}]
    assert match([], truth, [], 0.25, 0.5) == ([], truth)
    assert match(pred, [], [[]], 0.25, 0.5) == (pred, [])


def test_sparse_class_ids():
    metrics = SimpleNamespace(names={0: 'a', 1: 'b'}, nt_per_class=[0, 3], ap_class_index=[1],
                              class_result=lambda i: [(0.1, 0.2, 0.3, 0.4)][i])
    a, b = class_scores(metrics)
    assert a['P'] is None and b['mAP50-95'] == 0.4 and b['instances'] == 3
