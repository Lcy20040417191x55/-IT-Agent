# 按章节将投影仪手册写入本地 Chroma，并提供按型号检索的命令行入口。
import argparse
import os
import re
from functools import cache
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parents[1]
EMBEDDING = os.getenv('MANUAL_EMBEDDING', 'bge')
if EMBEDDING not in ('bge', 'minilm'):
    raise ValueError('MANUAL_EMBEDDING 只能是 bge 或 minilm')
HEADING = re.compile(r'^(?:#{1,6}\s+|第[零一二三四五六七八九十百〇两\d]+[章节]|[一二三四五六七八九十]+、)')


def split_chapters(text):
    """按独占一行的标题切分，保留首章前的正文。"""
    chapter, lines = '未分章', []
    for line in text.splitlines():
        if not HEADING.match(line.strip()):
            lines.append(line)
            continue
        body = '\n'.join(lines).strip()
        if body:
            yield chapter, body
        chapter, lines = line.strip().lstrip('#').strip(), []
    body = '\n'.join(lines).strip()
    if body:
        yield chapter, body


@cache
def load_bge():
    """首次下载固定版本的中文模型，后续复用本地缓存。"""
    from huggingface_hub import hf_hub_download
    from onnxruntime import InferenceSession
    from tokenizers import Tokenizer

    def fetch(name):
        return hf_hub_download('Xenova/bge-small-zh-v1.5', name,
                               revision='75c43b069aac4d136ba6bc1122f995fedcfd2781')

    tokenizer = Tokenizer.from_file(fetch('tokenizer.json'))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=512)
    session = InferenceSession(fetch('onnx/model.onnx'), providers=['CPUExecutionProvider'])
    return tokenizer, session


def embed(texts):
    """提取 BGE 首个标记的向量，并归一化。"""
    import numpy as np

    tokenizer, session = load_bge()
    tokens = tokenizer.encode_batch(texts)
    inputs = {
        'input_ids': np.array([t.ids for t in tokens], dtype=np.int64),
        'attention_mask': np.array([t.attention_mask for t in tokens], dtype=np.int64),
        'token_type_ids': np.array([t.type_ids for t in tokens], dtype=np.int64),
    }
    vectors = session.run(None, inputs)[0][:, 0, :]
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@cache
def manuals():
    """不同模型使用独立索引，避免混用向量。"""
    folder = 'chroma_db_bge' if EMBEDDING == 'bge' else 'chroma_db'
    client = chromadb.PersistentClient(path=str(ROOT / folder))
    return client.get_or_create_collection('manuals', configuration={'hnsw': {'space': 'cosine'}})


def ingest():
    """按文件名和章节序号更新记录，清理已移除的章节。"""
    ids, docs, metadata = [], [], []
    for path in sorted((ROOT / 'data').glob('*.txt')):
        text = path.read_text(encoding='utf-8-sig')
        for i, (chapter, body) in enumerate(split_chapters(text)):
            ids.append(f'{path.name}:{i}')
            docs.append(f'{chapter}\n{body}')
            metadata.append({'model': path.stem, 'chapter': chapter, 'source': path.name})
    if not ids:
        raise SystemExit('data/ 中没有有效的 .txt 手册，未修改索引。')
    collection = manuals()
    old_ids = set(collection.get(include=[])['ids'])
    vectors = embed(docs) if EMBEDDING == 'bge' else None
    collection.upsert(ids=ids, documents=docs, metadatas=metadata, embeddings=vectors)
    stale = old_ids.difference(ids)
    if stale:
        collection.delete(ids=list(stale))
    print(f'已入库 {len(ids)} 个片段。')


def search(query, model, k=4):
    """仅检索指定型号，将余弦距离转换为相似度。"""
    if k < 1:
        raise ValueError('k 必须为正整数')
    inputs = {'query_embeddings': embed([query])} if EMBEDDING == 'bge' else {'query_texts': [query]}
    result = manuals().query(**inputs, where={'model': model}, n_results=k)
    return [
        {'text': doc.partition('\n')[2], 'chapter': meta['chapter'], 'score': 1 - distance}
        for doc, meta, distance in zip(
            result['documents'][0], result['metadatas'][0], result['distances'][0]
        )
    ]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='投影仪手册入库和检索')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('ingest', help='同步 data/ 下的所有手册')
    lookup = commands.add_parser('search', help='按型号检索')
    lookup.add_argument('query')
    lookup.add_argument('model')
    lookup.add_argument('-k', type=int, default=4)
    args = parser.parse_args()
    if args.command == 'ingest':
        ingest()
    else:
        if args.k < 1:
            parser.error('k 必须为正整数')
        hits = search(args.query, args.model, args.k)
        if not hits:
            print('没有匹配片段，请检查型号或先执行入库。')
        for hit in hits:
            print(f"[{hit['score']:.4f}] {hit['chapter']}\n{hit['text']}\n")
