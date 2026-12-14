# 用临时手册和内存 Chroma 验证切分、入库和检索，不加载向量模型。
import chromadb
import pytest

import ingest


@pytest.fixture
def index(tmp_path, monkeypatch):
    """用固定的二维向量区分故障，避免依赖模型下载和推理结果。"""
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'A.txt').write_text('# 无信号\n检查 HDMI\n# 模糊\n调整焦距', encoding='utf-8')
    (data / 'B.txt').write_text('# 无信号\n检查 VGA', encoding='utf-8')
    client = chromadb.EphemeralClient()
    collection = client.create_collection('test_manuals', configuration={'hnsw': {'space': 'cosine'}})

    def embed(texts):
        return [[1.0, 0.0] if '无信号' in text else [0.0, 1.0] for text in texts]

    monkeypatch.setattr(ingest, 'ROOT', tmp_path)
    monkeypatch.setattr(ingest, 'EMBEDDING', 'bge')
    monkeypatch.setattr(ingest, 'embed', embed)
    monkeypatch.setattr(ingest, 'manuals', lambda: collection)
    try:
        ingest.ingest()
        yield collection
    finally:
        client.delete_collection('test_manuals')


def test_split_chapters():
    text = '前言\n# 空章\n第一章 开机\n按电源键\n## 无信号\n检查线缆'
    assert list(ingest.split_chapters(text)) == [
        ('未分章', '前言'), ('第一章 开机', '按电源键'), ('无信号', '检查线缆')
    ]


def test_sync_manuals(index):
    """重复入库不新增记录，手册删减后清理旧片段。"""
    ingest.ingest()
    assert index.count() == 3
    assert index.get(ids=['A.txt:0'])['metadatas'] == [
        {'model': 'A', 'chapter': '无信号', 'source': 'A.txt'}
    ]
    (ingest.ROOT / 'data/A.txt').write_text('# 无信号\n更换线缆', encoding='utf-8')
    ingest.ingest()
    assert index.count() == 2
    assert ingest.search('无信号', 'A')[0]['text'] == '更换线缆'


def test_search_filters_and_ranks(index):
    hits = ingest.search('无信号', 'A')
    assert [h['text'] for h in hits] == ['检查 HDMI', '调整焦距']
    assert [h['score'] for h in hits] == pytest.approx([1.0, 0.0])
    best = ingest.search('模糊', 'A', k=1)
    assert [h['chapter'] for h in best] == ['模糊']
    assert ingest.search('无信号', 'B')[0]['text'] == '检查 VGA'
    assert ingest.search('无信号', '未知型号') == []


def test_invalid_k():
    with pytest.raises(ValueError, match='正整数'):
        ingest.search('无信号', 'A', k=0)
